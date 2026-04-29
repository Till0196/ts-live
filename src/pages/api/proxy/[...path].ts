import type { NextApiRequest, NextApiResponse } from 'next'
import http from 'http'
import https from 'https'
import { URL } from 'url'
import type { IncomingMessage, ClientRequest } from 'http'

export const config = {
  api: {
    bodyParser: false,
    responseLimit: false,
  },
}

const HOP_BY_HOP = new Set([
  'connection',
  'keep-alive',
  'proxy-authenticate',
  'proxy-authorization',
  'te',
  'trailer',
  'transfer-encoding',
  'upgrade',
  'host',
])

let proxyReqCounter = 0

// タブ閉じなどで Chrome のページが消えると、TCP は alive なのにデータを読む
// 主体が居なくなる。すると res.write のバッファが詰まって drain が来なくなる。
// この時間 drain が来なければ切断扱いにする。
// origin 置換と組み合わせるので、視聴中の back-pressure 耐性を考えて長めに。
const BACKPRESSURE_TIMEOUT_MS = 30000

// 同一クライアント (IP + Origin) からのアクティブなストリーム handler を保持。
// HMR で再ロードされても消えないよう globalThis に。
const g = globalThis as unknown as {
  __tsliveActiveStreams?: Map<string, Set<() => void>>
}
if (!g.__tsliveActiveStreams) g.__tsliveActiveStreams = new Map()
const activeStreams = g.__tsliveActiveStreams

export default async function handler(req: NextApiRequest, res: NextApiResponse) {
  const reqId = ++proxyReqCounter
  const origin = req.headers['x-forwarded-origin']
  if (typeof origin !== 'string' || !origin) {
    res.status(400).json({ error: 'X-Forwarded-Origin header required' })
    return
  }

  const segments = (req.query.path as string[] | undefined) ?? []
  const queryIdx = req.url?.indexOf('?') ?? -1
  const search = queryIdx >= 0 ? req.url!.slice(queryIdx) : ''
  const target = `${origin.replace(/\/+$/, '')}/${segments.join('/')}${search}`
  const isStream = segments.includes('stream')
  const log = (msg: string) => {
    if (isStream) console.log(`[proxy#${reqId}] ${msg}`)
  }
  log(`start ${target}`)

  const headers: Record<string, string> = {}
  for (const [k, v] of Object.entries(req.headers)) {
    const key = k.toLowerCase()
    if (HOP_BY_HOP.has(key) || key === 'x-forwarded-origin') continue
    if (Array.isArray(v)) headers[k] = v.join(',')
    else if (typeof v === 'string') headers[k] = v
  }

  let upstreamReq: ClientRequest | null = null
  let upstreamRes: IncomingMessage | null = null
  let aborted = false
  let bytesWritten = 0

  const cleanup = (reason: string) => {
    if (aborted) return
    aborted = true
    const sock = upstreamReq?.socket
    log(`cleanup (${reason}) upstreamReq=${!!upstreamReq} sock=${!!sock} destroyed=${sock?.destroyed}`)
    // 上流コネクションを確実に切る。socket.destroy() で TCP を切断し、
    // mirakurun 側の req.on('close') を発火させる。
    if (upstreamRes) {
      try {
        upstreamRes.destroy()
      } catch {}
    }
    if (upstreamReq) {
      try {
        upstreamReq.destroy()
      } catch {}
      try {
        sock?.destroy()
      } catch {}
    }
    if (!res.writableEnded) {
      try {
        res.destroy()
      } catch {}
    }
  }

  // 同一クライアントの新規ストリーム要求が来たら古いストリームを kill する仕組み。
  // Chrome は fetch abort 時も TCP keep-alive を維持してしまい、
  // サーバ側で「クライアントが切断した」と判別するのが困難なため、
  // この明示的な置換が一番確実。
  // クライアントを (IP + X-Forwarded-Origin) で識別。同 IP 同 mirakurun への
  // 新規 stream があれば、既存の stream はもう見ていないとみなして kill する。
  let registryKey: string | null = null
  let registeredCleanup: (() => void) | null = null
  if (isStream) {
    const ip = req.socket?.remoteAddress ?? 'unknown'
    registryKey = `${ip}|${origin}`

    // 既存のストリームを全て kill
    const existing = activeStreams.get(registryKey)
    if (existing && existing.size > 0) {
      log(`replacing ${existing.size} existing stream(s) for ${registryKey}`)
      for (const old of existing) {
        try {
          old()
        } catch {}
      }
      existing.clear()
    }
    // 自分を登録
    registeredCleanup = () => cleanup('replaced by new stream')
    let set = activeStreams.get(registryKey)
    if (!set) {
      set = new Set()
      activeStreams.set(registryKey, set)
    }
    set.add(registeredCleanup)
  }

  const unregister = () => {
    if (!registryKey || !registeredCleanup) return
    const set = activeStreams.get(registryKey)
    if (set) {
      set.delete(registeredCleanup)
      if (set.size === 0) activeStreams.delete(registryKey)
    }
  }

  req.on('close', () => {
    log('req close event')
    cleanup('req close')
    unregister()
  })
  res.on('close', () => {
    log('res close event')
    cleanup('res close')
    unregister()
  })
  req.on('error', (e) => cleanup(`req error: ${e.message}`))
  res.on('error', (e) => cleanup(`res error: ${e.message}`))
  // Next.js が close イベントをラップして遅延させることがあるので、
  // 下層の TCP socket にも直接リスナを付ける。
  const clientSocket = req.socket
  if (clientSocket) {
    clientSocket.on('close', () => {
      log('client socket close')
      cleanup('client socket close')
      unregister()
    })
    clientSocket.on('end', () => log('client socket end'))
  }

  try {
    const method = req.method ?? 'GET'
    const targetUrl = new URL(target)
    const isHttps = targetUrl.protocol === 'https:'
    const requestFn = isHttps ? https.request : http.request

    // keep-alive を切って Agent も使わない。abort 時に確実に TCP を切るため。
    const upstream = await new Promise<IncomingMessage>((resolve, reject) => {
      const r = requestFn(
        {
          protocol: targetUrl.protocol,
          hostname: targetUrl.hostname,
          port: targetUrl.port,
          path: targetUrl.pathname + targetUrl.search,
          method,
          headers,
          agent: false,
        },
        (response) => resolve(response)
      )
      upstreamReq = r
      r.on('error', reject)
      const hasBody = method !== 'GET' && method !== 'HEAD'
      if (hasBody) {
        req.pipe(r)
      } else {
        r.end()
      }
    })

    upstreamRes = upstream
    upstream.socket?.on('close', (hadError) => log(`upstream socket close hadError=${hadError}`))
    upstream.socket?.on('end', () => log('upstream socket end'))

    if (aborted) {
      try {
        upstream.destroy()
      } catch {}
      return
    }

    res.status(upstream.statusCode ?? 502)
    for (const [key, value] of Object.entries(upstream.headers)) {
      if (HOP_BY_HOP.has(key.toLowerCase())) continue
      if (value === undefined) continue
      res.setHeader(key, value as string | string[])
    }
    // ストリーミングは使い捨てコネクションにして、Chrome のタブ閉じで
    // TCP が即座に閉じるようにする。keep-alive のままだと Chrome が
    // 接続をプールに残すため、サーバ側で切断検出が大幅に遅延する。
    if (isStream) {
      res.setHeader('Connection', 'close')
      // Next.js dev server の compression middleware が Transform stream で
      // ラップして close 伝播を遅延させるため、明示的に identity にして迂回。
      res.setHeader('Content-Encoding', 'identity')
      res.setHeader('Cache-Control', 'no-transform')
    }

    upstream.on('error', (e) => {
      log(`upstream error: ${e.message}`)
      cleanup(`upstream error: ${e.message}`)
    })

    let drainTimer: NodeJS.Timeout | null = null
    const progressTimer = setInterval(() => {
      if (aborted) {
        clearInterval(progressTimer)
        return
      }
      log(`progress bytesWritten=${bytesWritten} resWritableLength=${res.writableLength} resWritableNeedDrain=${res.writableNeedDrain}`)
    }, 5000)
    upstream.on('close', () => clearInterval(progressTimer))
    upstream.on('end', () => clearInterval(progressTimer))
    upstream.on('data', (chunk: Buffer) => {
      if (aborted) return
      bytesWritten += chunk.length
      const ok = res.write(chunk)
      if (!ok) {
        upstream.pause()
        if (drainTimer) clearTimeout(drainTimer)
        drainTimer = setTimeout(() => {
          log('drain timeout — client gone (e.g. tab closed)')
          cleanup('drain timeout')
        }, BACKPRESSURE_TIMEOUT_MS)
        res.once('drain', () => {
          if (drainTimer) {
            clearTimeout(drainTimer)
            drainTimer = null
          }
          if (!aborted) upstream.resume()
        })
      }
    })

    await new Promise<void>((resolve) => {
      upstream.on('end', () => {
        if (drainTimer) clearTimeout(drainTimer)
        resolve()
      })
      upstream.on('close', () => {
        if (drainTimer) clearTimeout(drainTimer)
        resolve()
      })
    })

    if (!res.writableEnded) {
      res.end()
    }
  } catch (e: unknown) {
    const err = e as { name?: string; message?: string; code?: string }
    if (aborted) return
    console.error(`[proxy#${reqId}] error`, target, err)
    if (!res.headersSent) {
      res.status(502).json({ error: err?.message ?? 'proxy error' })
    } else if (!res.writableEnded) {
      res.end()
    }
  } finally {
    log(`handler end (bytesWritten=${bytesWritten})`)
    unregister()
  }
}
