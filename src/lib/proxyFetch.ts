export const proxyFetch = (
  origin: string,
  path: string,
  init?: RequestInit
): Promise<Response> => {
  const headers = new Headers(init?.headers)
  headers.set('X-Forwarded-Origin', origin)
  const normalized = path.startsWith('/') ? path : `/${path}`
  return fetch(`/api/proxy${normalized}`, { ...init, headers })
}
