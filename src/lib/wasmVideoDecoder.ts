// WebCodecs HW デコーダ (H.264/HEVC) の VideoFrame を WebGPU compute shader で I420 に
// 変換し、readback ring buffer 経由で wasm 側 videoFrameQueue に push する。
//
// HW デコードされた VideoFrame は format=null になることがあり (10bit HEVC など)、
// その場合 frame.copyTo() が使えない。そこで importExternalTexture で GPU テクスチャ
// として取り込み、compute shader で BT.709 limited-range YUV にして CPU に readback する。
import { WasmModule } from './wasmmodule'

interface VideoConfigInfo {
  codec: string
  width: number
  height: number
  timeBaseNum: number
  timeBaseDen: number
}

interface VideoChunkInfo {
  data: Uint8Array
  pts: number
  isKey: boolean
  timeBaseNum: number
  timeBaseDen: number
}

const CODEC_STRINGS: Record<string, string[]> = {
  h264: ['avc1.640028', 'avc1.4D4028', 'avc1.42E028'],
  hevc: ['hev1.1.6.L150.B0', 'hev1.1.6.L153.B0'],
}

let mod: WasmModule | null = null
let device: any /* GPUDevice */ = null
let decoder: VideoDecoder | null = null
let configuring = false
let configured = false
let gotKeySinceConfig = false
let disposed = false
let timeBaseNum = 0
let timeBaseDen = 0
const ptsMap = new Map<number, number>()
let pendingChunks: VideoChunkInfo[] = []
let fallbackRequested = false
let configuredAtMs = 0

// WebGPU resources (lazy init)
let computePipeline: any = null
let bindGroupLayout: any = null
let sampler: any = null
let yStorageBuf: any = null
let uStorageBuf: any = null
let vStorageBuf: any = null
let uniformBuf: any = null

interface ReadbackSet {
  y: any
  u: any
  v: any
  busy: Promise<void> | null
}

const RING = 3
let readbackSets: ReadbackSet[] = []
let ringIdx = 0
let bufferW = 0
let bufferH = 0
let pushChain: Promise<void> = Promise.resolve()

// wasm 側の I420 受け渡しバッファ。フレームサイズが変わらない限り使い回す。
let wasmBufPtr = 0
let wasmBufSize = 0

const COMPUTE_WGSL = /* wgsl */ `
struct Uniforms {
  width: u32,
  height: u32,
  yStrideU32: u32,
  uvStrideU32: u32,
}

@group(0) @binding(0) var s: sampler;
@group(0) @binding(1) var t: texture_external;
@group(0) @binding(2) var<storage, read_write> yPlane: array<u32>;
@group(0) @binding(3) var<storage, read_write> uPlane: array<u32>;
@group(0) @binding(4) var<storage, read_write> vPlane: array<u32>;
@group(0) @binding(5) var<uniform> uni: Uniforms;

fn rgb2y(rgb: vec3<f32>) -> f32 {
  let y = 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
  return y * (219.0 / 255.0) + (16.0 / 255.0);
}
fn rgb2u(rgb: vec3<f32>) -> f32 {
  let y = 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
  let u = (rgb.b - y) / 1.8556;
  return u * (224.0 / 255.0) + (128.0 / 255.0);
}
fn rgb2v(rgb: vec3<f32>) -> f32 {
  let y = 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
  let v = (rgb.r - y) / 1.5748;
  return v * (224.0 / 255.0) + (128.0 / 255.0);
}
fn pack4(a: f32, b: f32, c: f32, d: f32) -> u32 {
  let aa = u32(clamp(a * 255.0, 0.0, 255.0));
  let bb = u32(clamp(b * 255.0, 0.0, 255.0));
  let cc = u32(clamp(c * 255.0, 0.0, 255.0));
  let dd = u32(clamp(d * 255.0, 0.0, 255.0));
  return aa | (bb << 8u) | (cc << 16u) | (dd << 24u);
}

@compute @workgroup_size(8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let baseX = gid.x * 8u;
  let baseY = gid.y * 2u;
  let w = uni.width;
  let h = uni.height;
  if (baseX >= w || baseY >= h) { return; }

  let invW = 1.0 / f32(w);
  let invH = 1.0 / f32(h);

  var rgb: array<vec3<f32>, 16>;
  for (var j: u32 = 0u; j < 2u; j = j + 1u) {
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
      let uv = vec2<f32>(
        (f32(baseX + i) + 0.5) * invW,
        (f32(baseY + j) + 0.5) * invH,
      );
      rgb[j * 8u + i] = textureSampleBaseClampToEdge(t, s, uv).rgb;
    }
  }

  let yStr = uni.yStrideU32;
  let yIdx0 = (baseY + 0u) * yStr + (baseX / 4u);
  let yIdx1 = (baseY + 1u) * yStr + (baseX / 4u);
  yPlane[yIdx0 + 0u] = pack4(rgb2y(rgb[0]),  rgb2y(rgb[1]),  rgb2y(rgb[2]),  rgb2y(rgb[3]));
  yPlane[yIdx0 + 1u] = pack4(rgb2y(rgb[4]),  rgb2y(rgb[5]),  rgb2y(rgb[6]),  rgb2y(rgb[7]));
  yPlane[yIdx1 + 0u] = pack4(rgb2y(rgb[8]),  rgb2y(rgb[9]),  rgb2y(rgb[10]), rgb2y(rgb[11]));
  yPlane[yIdx1 + 1u] = pack4(rgb2y(rgb[12]), rgb2y(rgb[13]), rgb2y(rgb[14]), rgb2y(rgb[15]));

  // chroma 4:2:0: 2x2 RGB ブロックを平均してサブサンプル
  let blk0 = (rgb[0]  + rgb[1]  + rgb[8]  + rgb[9])  * 0.25;
  let blk1 = (rgb[2]  + rgb[3]  + rgb[10] + rgb[11]) * 0.25;
  let blk2 = (rgb[4]  + rgb[5]  + rgb[12] + rgb[13]) * 0.25;
  let blk3 = (rgb[6]  + rgb[7]  + rgb[14] + rgb[15]) * 0.25;

  let uvStr = uni.uvStrideU32;
  let uvIdx = (baseY / 2u) * uvStr + (baseX / 8u);
  uPlane[uvIdx] = pack4(rgb2u(blk0), rgb2u(blk1), rgb2u(blk2), rgb2u(blk3));
  vPlane[uvIdx] = pack4(rgb2v(blk0), rgb2v(blk1), rgb2v(blk2), rgb2v(blk3));
}
`

function ensurePipeline() {
  if (computePipeline || !device) return
  bindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4 /* GPUShaderStage.COMPUTE */, sampler: { type: 'filtering' } },
      { binding: 1, visibility: 4, externalTexture: {} },
      { binding: 2, visibility: 4, buffer: { type: 'storage' } },
      { binding: 3, visibility: 4, buffer: { type: 'storage' } },
      { binding: 4, visibility: 4, buffer: { type: 'storage' } },
      { binding: 5, visibility: 4, buffer: { type: 'uniform' } },
    ],
  })
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] })
  const shaderModule = device.createShaderModule({ code: COMPUTE_WGSL })
  computePipeline = device.createComputePipeline({
    layout,
    compute: { module: shaderModule, entryPoint: 'main' },
  })
  sampler = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest' })
  uniformBuf = device.createBuffer({
    size: 16,
    usage: 0x40 /* UNIFORM */ | 0x8 /* COPY_DST */,
  })
}

function destroyBuffers() {
  for (const b of [yStorageBuf, uStorageBuf, vStorageBuf]) {
    try { b?.destroy() } catch {}
  }
  yStorageBuf = null
  uStorageBuf = null
  vStorageBuf = null
  for (const s of readbackSets) {
    try { s.y?.destroy() } catch {}
    try { s.u?.destroy() } catch {}
    try { s.v?.destroy() } catch {}
  }
  readbackSets = []
  ringIdx = 0
  bufferW = 0
  bufferH = 0
}

function ensureBuffers(w: number, h: number) {
  if (!device) return
  if (bufferW === w && bufferH === h && readbackSets.length === RING) return
  destroyBuffers()
  const ySize = w * h
  const uSize = (w >> 1) * (h >> 1)
  const vSize = uSize
  const STORAGE = 0x80
  const COPY_SRC = 0x4
  const COPY_DST = 0x8
  const MAP_READ = 0x1
  yStorageBuf = device.createBuffer({ size: ySize, usage: STORAGE | COPY_SRC })
  uStorageBuf = device.createBuffer({ size: uSize, usage: STORAGE | COPY_SRC })
  vStorageBuf = device.createBuffer({ size: vSize, usage: STORAGE | COPY_SRC })
  for (let i = 0; i < RING; i++) {
    readbackSets.push({
      y: device.createBuffer({ size: ySize, usage: MAP_READ | COPY_DST }),
      u: device.createBuffer({ size: uSize, usage: MAP_READ | COPY_DST }),
      v: device.createBuffer({ size: vSize, usage: MAP_READ | COPY_DST }),
      busy: null,
    })
  }
  bufferW = w
  bufferH = h
}

function ensureWasmBuf(total: number) {
  if (!mod) return 0
  if (wasmBufPtr && wasmBufSize >= total) return wasmBufPtr
  if (wasmBufPtr) {
    try { (mod as any)._free(wasmBufPtr) } catch {}
  }
  wasmBufPtr = (mod as any)._malloc(total)
  wasmBufSize = total
  return wasmBufPtr
}

async function pickSupportedCodec(
  base: string,
  width: number,
  height: number
): Promise<VideoDecoderConfig | null> {
  const candidates = CODEC_STRINGS[base] ?? []
  for (const codec of candidates) {
    const cfg: VideoDecoderConfig = {
      codec,
      codedWidth: width,
      codedHeight: height,
    }
    try {
      const support = await VideoDecoder.isConfigSupported(cfg)
      if (support.supported && support.config) {
        return support.config
      }
    } catch (e) {
      console.warn('isConfigSupported threw', codec, e)
    }
  }
  return null
}

async function onConfig(info: VideoConfigInfo) {
  if (decoder) {
    try { decoder.close() } catch {}
    decoder = null
  }
  // 新しいストリーム開始: 前回の dispose() で立てた抑止フラグを解除
  disposed = false
  fallbackRequested = false
  configured = false
  configuring = true
  gotKeySinceConfig = false
  pendingChunks = []
  ptsMap.clear()
  earlyChunkCount = 0
  sawVpsWithoutIrap = false
  timeBaseNum = info.timeBaseNum
  timeBaseDen = info.timeBaseDen

  const cfg = await pickSupportedCodec(info.codec, info.width, info.height)
  if (!cfg) {
    console.error('[wasmVideoDecoder] no supported codec for', info.codec)
    configuring = false
    return
  }
  const dec = new VideoDecoder({
    output: handleFrame,
    error: e => {
      console.error('[wasmVideoDecoder] decoder error', e)
    },
  })
  try {
    dec.configure(cfg)
  } catch (e) {
    console.error('[wasmVideoDecoder] configure threw', e)
    configuring = false
    return
  }
  decoder = dec
  configured = true
  configuring = false
  configuredAtMs = performance.now()

  const queued = pendingChunks
  pendingChunks = []
  for (const c of queued) {
    feedChunk(c)
  }
}

function maybeRequestFallback() {
  if (fallbackRequested || !mod) return
  fallbackRequested = true
  console.warn('[wasmVideoDecoder] WebCodecs cannot decode this stream (no IRAP). Falling back to wasm sw decoder.')
  try { decoder?.close() } catch {}
  decoder = null
  configured = false
  pendingChunks = []
  ptsMap.clear()
  ;(mod as any).requestSwDecodeFallback?.()
}

function feedChunk(info: VideoChunkInfo) {
  if (fallbackRequested) return
  const dec = decoder
  if (!dec || dec.state !== 'configured') return
  if (!gotKeySinceConfig) {
    if (!info.isKey) {
      // configure 後 6 秒待ってもキーが来なければフォールバック
      if (configuredAtMs && performance.now() - configuredAtMs > 6000) {
        maybeRequestFallback()
      }
      return
    }
    gotKeySinceConfig = true
  }
  const tsUs = Math.round((info.pts * 1e6 * info.timeBaseNum) / info.timeBaseDen)
  ptsMap.set(tsUs, info.pts)
  try {
    dec.decode(
      new EncodedVideoChunk({
        type: info.isKey ? 'key' : 'delta',
        timestamp: tsUs,
        data: info.data,
      })
    )
  } catch (e: any) {
    if (String(e?.message || e).includes('key frame')) {
      maybeRequestFallback()
    } else {
      console.error('[wasmVideoDecoder] decode threw', e)
    }
  }
}

// 最初の N チャンクで NAL を見て、IRAP が無い HEVC ストリーム (GDR 専用) を
// 早期検出してフォールバックする。
let earlyChunkCount = 0
let sawVpsWithoutIrap = false
function quickScanForGdr(d: Uint8Array): { hasIrap: boolean; hasVps: boolean } {
  let hasIrap = false
  let hasVps = false
  const n = d.length
  for (let i = 0; i + 4 < n; i++) {
    let sc = 0
    if (d[i] === 0 && d[i + 1] === 0 && d[i + 2] === 1) sc = 3
    else if (d[i] === 0 && d[i + 1] === 0 && d[i + 2] === 0 && d[i + 3] === 1) sc = 4
    if (sc) {
      const t = (d[i + sc] >> 1) & 0x3f
      if (t >= 16 && t <= 23) hasIrap = true
      else if (t === 32) hasVps = true
      i += sc
    }
  }
  return { hasIrap, hasVps }
}

function onChunk(info: VideoChunkInfo) {
  if (fallbackRequested) return
  // GDR 専用 HEVC の早期検出: 最初の 60 チャンク (≒1秒) を観察し、
  // VPS だけが現れて IRAP が一度も来なければ即フォールバック。
  if (earlyChunkCount < 60 && !gotKeySinceConfig) {
    earlyChunkCount++
    const r = quickScanForGdr(info.data)
    if (r.hasIrap) {
      // IRAP あり → 通常 path で OK。以降スキャンしない。
      earlyChunkCount = 60
    } else if (r.hasVps) {
      sawVpsWithoutIrap = true
    }
    if (earlyChunkCount >= 60 && sawVpsWithoutIrap) {
      maybeRequestFallback()
      return
    }
  }
  // すぐ feed できる場合は data.slice() を省略 (EncodedVideoChunk が内部コピーする)
  if (configured && !configuring && pendingChunks.length === 0) {
    feedChunk(info)
    return
  }
  // 保留する場合のみコピー (info.data は wasm メモリの view で次の呼び出しで上書きされる)
  pendingChunks.push({
    data: info.data.slice(),
    pts: info.pts,
    isKey: info.isKey,
    timeBaseNum: info.timeBaseNum,
    timeBaseDen: info.timeBaseDen,
  })
  if (pendingChunks.length > 240) {
    let lastKey = -1
    for (let i = pendingChunks.length - 1; i >= 0; i--) {
      if (pendingChunks[i].isKey) { lastKey = i; break }
    }
    if (lastKey > 0) {
      pendingChunks = pendingChunks.slice(lastKey)
    }
  }
}

function handleFrame(frame: VideoFrame) {
  if (disposed || !mod || !device) {
    frame.close()
    return
  }
  const w = frame.codedWidth
  const h = frame.codedHeight
  // shader が 8x2 ブロック単位に処理する都合上、w%8==0 && h%2==0 を前提にする
  if ((w & 7) !== 0 || (h & 1) !== 0) {
    console.warn('[wasmVideoDecoder] unsupported frame dim', w, h)
    frame.close()
    return
  }

  ensurePipeline()
  ensureBuffers(w, h)

  const ySize = w * h
  const uSize = (w >> 1) * (h >> 1)
  const vSize = uSize
  const yStrideU32 = w >> 2
  const uvStrideU32 = w >> 3

  const setIdx = ringIdx
  ringIdx = (ringIdx + 1) % RING
  const set = readbackSets[setIdx]

  const pts = ptsMap.get(frame.timestamp) ?? 0
  ptsMap.delete(frame.timestamp)

  const prevBusy = set.busy
  const myWork = (async () => {
    if (prevBusy) {
      try { await prevBusy } catch {}
    }
    if (disposed) {
      try { frame.close() } catch {}
      return
    }
    try {
      // ----- ここから先は importExternalTexture と submit を await を挟まずに行う -----
      const uniData = new Uint32Array([w, h, yStrideU32, uvStrideU32])
      device.queue.writeBuffer(uniformBuf, 0, uniData)

      let externalTexture: any
      try {
        externalTexture = device.importExternalTexture({ source: frame })
      } catch (e) {
        console.error('[wasmVideoDecoder] importExternalTexture failed', e)
        try { frame.close() } catch {}
        return
      }

      const bindGroup = device.createBindGroup({
        layout: bindGroupLayout,
        entries: [
          { binding: 0, resource: sampler },
          { binding: 1, resource: externalTexture },
          { binding: 2, resource: { buffer: yStorageBuf } },
          { binding: 3, resource: { buffer: uStorageBuf } },
          { binding: 4, resource: { buffer: vStorageBuf } },
          { binding: 5, resource: { buffer: uniformBuf } },
        ],
      })

      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      pass.setPipeline(computePipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(Math.ceil(w / 64), Math.ceil(h / 8))
      pass.end()
      encoder.copyBufferToBuffer(yStorageBuf, 0, set.y, 0, ySize)
      encoder.copyBufferToBuffer(uStorageBuf, 0, set.u, 0, uSize)
      encoder.copyBufferToBuffer(vStorageBuf, 0, set.v, 0, vSize)
      device.queue.submit([encoder.finish()])

      // submit 後は VideoFrame 不要 (externalTexture も期限切れで OK)
      try { frame.close() } catch {}

      const mapAll = Promise.all([
        set.y.mapAsync(1 /* READ */),
        set.u.mapAsync(1),
        set.v.mapAsync(1),
      ])

      // 投入順序を保つため pushChain にぶら下げる
      pushChain = pushChain
        .then(async () => {
          await mapAll
          if (disposed || !mod) {
            try { set.y.unmap() } catch {}
            try { set.u.unmap() } catch {}
            try { set.v.unmap() } catch {}
            return
          }
          const total = ySize + uSize + vSize
          const ptr = ensureWasmBuf(total)
          const heap = mod.HEAPU8
          try {
            // mapped range は ArrayBuffer。HEAPU8.set は ArrayBufferView を要求するが、
            // Uint8Array をその ArrayBuffer に直接被せるだけならコピーは発生しない。
            heap.set(new Uint8Array(set.y.getMappedRange()), ptr)
            heap.set(new Uint8Array(set.u.getMappedRange()), ptr + ySize)
            heap.set(new Uint8Array(set.v.getMappedRange()), ptr + ySize + uSize)
            mod.pushDecodedYuvFrame(
              ptr,
              w,
              ptr + ySize,
              w >> 1,
              ptr + ySize + uSize,
              w >> 1,
              w,
              h,
              pts,
              timeBaseNum,
              timeBaseDen,
              0
            )
          } finally {
            set.y.unmap()
            set.u.unmap()
            set.v.unmap()
          }
        })
        .catch(e => {
          console.error('[wasmVideoDecoder] readback failed', e)
          try { set.y.unmap() } catch {}
          try { set.u.unmap() } catch {}
          try { set.v.unmap() } catch {}
        })

      await pushChain
    } catch (e) {
      console.error('[wasmVideoDecoder] dispatch path threw', e)
      try { frame.close() } catch {}
    }
  })()

  set.busy = myWork
}

export function init(wasmMod: WasmModule, gpuDevice: any /* GPUDevice */) {
  mod = wasmMod
  device = gpuDevice
  disposed = false
  if (typeof VideoDecoder === 'undefined') {
    console.warn('[wasmVideoDecoder] VideoDecoder is not available')
    return
  }
  try {
    device.addEventListener?.('uncapturederror', (e: any) => {
      console.error('[wasmVideoDecoder] device uncapturedError', e?.error?.message || e)
    })
    device.lost?.then((info: any) => {
      console.error('[wasmVideoDecoder] device lost', info)
    })
  } catch (e) {
    console.warn('[wasmVideoDecoder] error listener setup failed', e)
  }
  wasmMod.setVideoConfigCallback(onConfig)
  wasmMod.setVideoChunkCallback(onChunk)
}

export function dispose() {
  disposed = true
  if (decoder) {
    try { decoder.close() } catch {}
    decoder = null
  }
  configured = false
  configuring = false
  gotKeySinceConfig = false
  pendingChunks = []
  ptsMap.clear()
  // pushChain は in-flight が完了した時点で disposed を見て push をスキップする。
  // ring slot の再利用のため次 init で disposed=false に戻る。
}
