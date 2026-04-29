export declare interface StatsData {
  time: number
  VideoFrameQueueSize: number
  AudioFrameQueueSize: number
  SDLQueuedAudioSize: number
  InputBufferSize: number
}

export declare interface WasmModule extends EmscriptenModule {
  getExceptionMsg(ex: number): string
  setLogLevelDebug(): void
  setLogLevelInfo(): void
  showVersionInfo(): void
  setCaptionCallback(
    callback: (pts: number, ptsTime: number, captionData: Uint8Array) => void
  ): void
  setStatsCallback(
    callback: ((statsDataList: Array<StatsData>) => void) | null
  ): void
  playFile(url: string): void
  getNextInputBuffer(size: number): Uint8Array
  commitInputData(size: number): void
  reset(): void
  setAudioGain(volume: number): void
  setDualMonoMode(mode: number): void
  setVideoChunkCallback(
    callback: (info: {
      data: Uint8Array
      pts: number
      isKey: boolean
      timeBaseNum: number
      timeBaseDen: number
    }) => void
  ): void
  setVideoConfigCallback(
    callback: (info: {
      codec: string
      width: number
      height: number
      timeBaseNum: number
      timeBaseDen: number
    }) => void
  ): void
  pushDecodedYuvFrame(
    yPtr: number,
    yStride: number,
    uPtr: number,
    uStride: number,
    vPtr: number,
    vStride: number,
    width: number,
    height: number,
    pts: number,
    timeBaseNum: number,
    timeBaseDen: number,
    isKey: number
  ): void
  requestSwDecodeFallback(): void
}
export declare var Module: WasmModule
