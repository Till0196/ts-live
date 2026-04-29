#include <chrono>
#include <condition_variable>
#include <deque>
#include <emscripten/bind.h>
#include <emscripten/emscripten.h>
#include <emscripten/fetch.h>
#include <emscripten/val.h>
#include <mutex>
#include <spdlog/spdlog.h>
#include <thread>

#include "../audio/audioworklet.hpp"
#include "../video/webgpu.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/channel_layout.h>
#include <libavutil/error.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

// tsreadex
#include <servicefilter.hpp>

CServiceFilter servicefilter;
int servicefilterRemain = 0;

const size_t MAX_INPUT_BUFFER = 64 * 1024 * 1024;
const size_t PROBE_SIZE = 1024 * 1024;
const size_t DEFAULT_WIDTH = 1920;
const size_t DEFAULT_HEIGHT = 1080;

std::chrono::system_clock::time_point startTime;

bool resetedDecoder = false;
std::uint8_t inputBuffer[MAX_INPUT_BUFFER];
std::mutex inputBufferMtx;
std::condition_variable waitCv;

size_t inputBufferReadIndex = 0;
size_t inputBufferWriteIndex = 0;

// for libav
AVCodecContext *videoCodecContext = nullptr;
AVCodecContext *audioCodecContext = nullptr;

std::deque<AVFrame *> videoFrameQueue, audioFrameQueue;
std::deque<std::pair<int64_t, std::vector<uint8_t>>> captionDataQueue;
std::mutex videoFrameMtx, audioFrameMtx, captionDataMtx;
bool videoFrameFound = false;

std::deque<AVPacket *> videoPacketQueue, audioPacketQueue;
std::mutex videoPacketMtx, audioPacketMtx;
std::condition_variable videoPacketCv, audioPacketCv;

AVStream *videoStream = nullptr;
std::vector<AVStream *> audioStreamList;
AVStream *captionStream = nullptr;

int64_t initPts = -1;

emscripten::val captionCallback = emscripten::val::null();

// WebCodecs HW デコード ハイブリッド
enum VideoDecodeMode { MODE_MPEG2_WASM = 0, MODE_H264_JS = 1, MODE_HEVC_JS = 2 };
VideoDecodeMode videoDecodeMode = MODE_MPEG2_WASM;
emscripten::val videoChunkCallback = emscripten::val::null();
emscripten::val videoConfigCallback = emscripten::val::null();

// JS 側の WebCodecs が IRAP を見つけられず再生できないストリーム
// (例: GAORA HD の GDR 専用 HEVC) では、JS 側からこのフラグを立てて
// wasm 内蔵の ffmpeg ソフトウェアデコーダにフォールバックする。
std::atomic<bool> swDecodeFallback{false};
void requestSwDecodeFallback() {
  spdlog::info("requestSwDecodeFallback: switching to wasm sw decoder");
  swDecodeFallback = true;
  waitCv.notify_all();
}

// Annex B パケット中に IRAP (HEVC) / IDR (H.264) NAL があるか走査する。
// FFmpeg parser が AV_PKT_FLAG_KEY を立て損ねるストリームのフォールバック。
static bool packetHasKeyNal(const uint8_t *data, int size, bool isHevc) {
  if (!data || size < 4)
    return false;
  int i = 0;
  while (i + 3 < size) {
    int sc = 0;
    if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1) {
      sc = 3;
    } else if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0 &&
               data[i + 3] == 1) {
      sc = 4;
    } else {
      i++;
      continue;
    }
    int nalStart = i + sc;
    if (nalStart >= size)
      break;
    if (isHevc) {
      int t = (data[nalStart] >> 1) & 0x3F;
      // BLA_W_LP=16 .. RSV_IRAP_VCL23=23
      if (t >= 16 && t <= 23)
        return true;
    } else {
      int t = data[nalStart] & 0x1F;
      if (t == 5) // IDR
        return true;
    }
    i = nalStart + 1;
  }
  return false;
}
bool videoConfigSent = false;

std::string playFileUrl;
std::thread downloaderThread;

bool resetedDownloader = false;

std::vector<emscripten::val> statsBuffer;

emscripten::val statsCallback = emscripten::val::null();

const size_t donwloadRangeSize = 2 * 1024 * 1024;
size_t downloadCount = 0;

// Callback register
void setCaptionCallback(emscripten::val callback) {
  captionCallback = callback;
}

void setStatsCallback(emscripten::val callback) {
  //
  statsCallback = callback;
}

void setVideoChunkCallback(emscripten::val callback) {
  videoChunkCallback = callback;
}

void setVideoConfigCallback(emscripten::val callback) {
  videoConfigCallback = callback;
}

// JS 側 (WebCodecs) でデコードした I420 を AVFrame 化して videoFrameQueue に push する。
// 主スレッドから呼ばれる前提（VideoDecoder.output ハンドラ）。
void pushDecodedYuvFrame(unsigned int yPtr, int yStride, unsigned int uPtr,
                         int uStride, unsigned int vPtr, int vStride, int width,
                         int height, double pts, int timeBaseNum,
                         int timeBaseDen, int isKey) {
  AVFrame *frame = av_frame_alloc();
  if (!frame) {
    return;
  }
  frame->format = AV_PIX_FMT_YUV420P;
  frame->width = width;
  frame->height = height;
  frame->pts = (int64_t)pts;
  frame->time_base.num = timeBaseNum;
  frame->time_base.den = timeBaseDen;
  if (isKey) {
    frame->flags |= AV_FRAME_FLAG_KEY;
  }
  if (av_frame_get_buffer(frame, 0) < 0) {
    spdlog::error("pushDecodedYuvFrame: av_frame_get_buffer failed");
    av_frame_free(&frame);
    return;
  }
  const uint8_t *ySrc = reinterpret_cast<const uint8_t *>(yPtr);
  const uint8_t *uSrc = reinterpret_cast<const uint8_t *>(uPtr);
  const uint8_t *vSrc = reinterpret_cast<const uint8_t *>(vPtr);
  int chromaW = width / 2;
  int chromaH = height / 2;
  // Y は stride が同じならまとめて 1 回 memcpy
  if (yStride == frame->linesize[0]) {
    memcpy(frame->data[0], ySrc, (size_t)yStride * height);
  } else {
    for (int i = 0; i < height; i++) {
      memcpy(frame->data[0] + frame->linesize[0] * i, ySrc + yStride * i,
             width);
    }
  }
  if (uStride == frame->linesize[1]) {
    memcpy(frame->data[1], uSrc, (size_t)uStride * chromaH);
  } else {
    for (int i = 0; i < chromaH; i++) {
      memcpy(frame->data[1] + frame->linesize[1] * i, uSrc + uStride * i,
             chromaW);
    }
  }
  if (vStride == frame->linesize[2]) {
    memcpy(frame->data[2], vSrc, (size_t)vStride * chromaH);
  } else {
    for (int i = 0; i < chromaH; i++) {
      memcpy(frame->data[2] + frame->linesize[2] * i, vSrc + vStride * i,
             chromaW);
    }
  }
  if (initPts < 0) {
    initPts = frame->pts;
  }
  std::lock_guard<std::mutex> lock(videoFrameMtx);
  videoFrameFound = true;
  videoFrameQueue.push_back(frame);
}

enum DualMonoMode { MAIN = 0, SUB = 1 };
DualMonoMode dualMonoMode = DualMonoMode::MAIN;

void setDualMonoMode(int mode) {
  //
  dualMonoMode = (DualMonoMode)mode;
}

// Buffer control
emscripten::val getNextInputBuffer(size_t nextSize) {
  std::lock_guard<std::mutex> lock(inputBufferMtx);
  if (inputBufferWriteIndex + nextSize >= MAX_INPUT_BUFFER &&
      inputBufferReadIndex > 0) {
    size_t remainSize = inputBufferWriteIndex - inputBufferReadIndex;
    memmove(&inputBuffer[0], &inputBuffer[inputBufferReadIndex], remainSize);
    inputBufferReadIndex = 0;
    inputBufferWriteIndex = remainSize;
  }
  if (inputBufferWriteIndex + nextSize >= MAX_INPUT_BUFFER) {
    spdlog::error("Buffer overflow");
    return emscripten::val::null();
  }
  auto retVal = emscripten::val(emscripten::typed_memory_view<uint8_t>(
      nextSize, &inputBuffer[inputBufferWriteIndex]));
  waitCv.notify_all();
  return retVal;
}

int read_packet(void *opaque, uint8_t *buf, int bufSize) {
  std::unique_lock<std::mutex> lock(inputBufferMtx);
  waitCv.wait(lock, [&] {
    return inputBufferWriteIndex - inputBufferReadIndex >= bufSize ||
           resetedDecoder;
  });
  if (resetedDecoder) {
    spdlog::debug("resetedDecoder detected in read_packet");
    return -1;
  }

  // 0x47: TS packet header sync_byte
  while (inputBuffer[inputBufferReadIndex] != 0x47 &&
         inputBufferReadIndex < inputBufferWriteIndex) {
    inputBufferReadIndex++;
  }

  // 前回返しきれなかったパケットがあれば消費する
  int copySize = 0;
  if (servicefilterRemain) {
    copySize = bufSize / 188 * 188;
    if (copySize > servicefilterRemain) {
      copySize = servicefilterRemain;
    }
    const auto &packets = servicefilter.GetPackets();
    memcpy(buf, packets.data() + packets.size() - servicefilterRemain,
           copySize);
    servicefilterRemain -= copySize;
    if (!servicefilterRemain) {
      servicefilter.ClearPackets();
    }
  }

  // servicefilterに1パケット（188バイト）だけ入れたからといって、
  // 出てくるのは1パケットとは限らない。色々追加される可能性がある
  while (!servicefilterRemain &&
         inputBufferReadIndex + 188 < inputBufferWriteIndex) {
    servicefilter.AddPacket(&inputBuffer[inputBufferReadIndex]);
    inputBufferReadIndex += 188;
    const auto &packets = servicefilter.GetPackets();
    servicefilterRemain = static_cast<int>(packets.size());
    if (servicefilterRemain) {
      int addSize = bufSize / 188 * 188 - copySize;
      if (addSize > servicefilterRemain) {
        addSize = servicefilterRemain;
      }
      memcpy(buf + copySize, packets.data(), addSize);
      copySize += addSize;
      servicefilterRemain -= addSize;
      if (!servicefilterRemain) {
        servicefilter.ClearPackets();
      }
    }
  }

  waitCv.notify_all();
  return copySize;
}

void commitInputData(size_t nextSize) {
  std::lock_guard<std::mutex> lock(inputBufferMtx);
  inputBufferWriteIndex += nextSize;
  waitCv.notify_all();
  spdlog::debug("commit {} bytes", nextSize);
}

// reset
void resetInternal() {
  downloadCount = 0;
  playFileUrl = std::string("");

  spdlog::info("downloaderThread joinable: {}", downloaderThread.joinable());
  if (downloaderThread.joinable()) {
    spdlog::info("join to downloader thread");
    downloaderThread.join();
    spdlog::info("done.");
  }
  {
    std::lock_guard<std::mutex> lock(inputBufferMtx);
    inputBufferReadIndex = 0;
    inputBufferWriteIndex = 0;
    servicefilter.ClearPackets();
    servicefilterRemain = 0;
  }
  {
    std::lock_guard<std::mutex> lock(videoPacketMtx);
    while (!videoPacketQueue.empty()) {
      auto ppacket = videoPacketQueue.front();
      videoPacketQueue.pop_front();
      av_packet_free(&ppacket);
    }
  }
  {
    std::lock_guard<std::mutex> lock(audioPacketMtx);
    while (!audioPacketQueue.empty()) {
      auto ppacket = audioPacketQueue.front();
      audioPacketQueue.pop_front();
      av_packet_free(&ppacket);
    }
  }
  {
    std::lock_guard<std::mutex> lock(videoFrameMtx);
    while (!videoFrameQueue.empty()) {
      auto frame = videoFrameQueue.front();
      videoFrameQueue.pop_front();
      av_frame_free(&frame);
    }
  }
  {
    std::lock_guard<std::mutex> lock(audioFrameMtx);
    while (!audioFrameQueue.empty()) {
      auto frame = audioFrameQueue.front();
      audioFrameQueue.pop_front();
      av_frame_free(&frame);
    }
  }
  videoStream = nullptr;
  audioStreamList.clear();
  captionStream = nullptr;
  videoFrameFound = false;
  videoDecodeMode = MODE_MPEG2_WASM;
  videoConfigSent = false;
}

void reset() {
  spdlog::debug("reset()");
  resetedDecoder = true;
  resetedDownloader = true;
  resetInternal();
}

void videoDecoderThreadFunc(bool &terminateFlag) {
  // GDR ストリーム (recovery point から開始) では、ffmpeg が「参照先 POC が無い」
  // 旨を大量に吐くが、数秒で収束するので fatal 以外は捨てる。
  av_log_set_level(AV_LOG_FATAL);
  // 起動時に WebCodecs (JS) で decode するモードなら、JS-drain と packet queue
  // を奪い合わないようにフォールバック要求が来るまで待機する。
  while (!terminateFlag && videoDecodeMode != MODE_MPEG2_WASM &&
         !swDecodeFallback.load()) {
    std::unique_lock<std::mutex> lock(videoPacketMtx);
    waitCv.wait_for(lock, std::chrono::milliseconds(200));
  }
  if (terminateFlag)
    return;
  // フォールバック発動直前まで JS-drain が消費していた古いパケットは捨てる。
  // 次に来る VPS/SPS/PPS から decode を始めれば数秒で映像が戻る。
  {
    std::lock_guard<std::mutex> lock(videoPacketMtx);
    while (!videoPacketQueue.empty()) {
      auto p = videoPacketQueue.front();
      videoPacketQueue.pop_front();
      av_packet_free(&p);
    }
  }
  // find decoder
  const AVCodec *videoCodec =
      avcodec_find_decoder(videoStream->codecpar->codec_id);
  if (videoCodec == nullptr) {
    spdlog::error("No supported decoder for Video ...");
    return;
  } else {
    spdlog::debug("Video Decoder created.");
  }

  // Codec Context
  videoCodecContext = avcodec_alloc_context3(videoCodec);
  if (videoCodecContext == nullptr) {
    spdlog::error("avcodec_alloc_context3 for video failed");
    return;
  } else {
    spdlog::debug("avcodec_alloc_context3 for video success.");
  }
  // open codec
  if (avcodec_parameters_to_context(videoCodecContext, videoStream->codecpar) <
      0) {
    spdlog::error("avcodec_parameters_to_context failed");
    return;
  }
  // HEVC / H.264 をマルチスレッドでデコードする。pthread_pool を事前確保している
  // 前提（CMakeLists.txt の PTHREAD_POOL_SIZE を参照）。
  // AudioWorklet や downloader 等とスレッドを取り合わないよう控えめに 2 にする。
  videoCodecContext->thread_count = 2;
  videoCodecContext->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
  if (avcodec_open2(videoCodecContext, videoCodec, nullptr) != 0) {
    spdlog::error("avcodec_open2 failed");
    return;
  }
  spdlog::info("avcodec for video open success. thread_count={} active_thread_type={}",
               videoCodecContext->thread_count,
               videoCodecContext->active_thread_type);

  AVFrame *frame = av_frame_alloc();

  // yuv420p 以外（10bit HEVC など）を yuv420p (8bit) に変換するための SwsContext
  SwsContext *swsCtx = nullptr;
  AVPixelFormat swsSrcFormat = AV_PIX_FMT_NONE;
  int swsSrcWidth = 0;
  int swsSrcHeight = 0;

  while (!terminateFlag) {
    AVPacket *ppacket;
    {
      std::unique_lock<std::mutex> lock(videoPacketMtx);
      videoPacketCv.wait(
          lock, [&] { return !videoPacketQueue.empty() || terminateFlag; });
      if (terminateFlag) {
        break;
      }
      ppacket = videoPacketQueue.front();
      videoPacketQueue.pop_front();
    }
    AVPacket &packet = *ppacket;

    int ret = avcodec_send_packet(videoCodecContext, &packet);
    if (ret != 0) {
      spdlog::error("avcodec_send_packet(video) failed: {} {}", ret,
                    av_err2str(ret));
      // SPS/PPS 不整合や参照フレーム不足でデコーダ状態が崩れた場合、
      // flush して次のキーフレームから再開できるようにする。
      // EAGAIN（出力をまず受け取れ）の場合は flush しない。
      if (ret != AVERROR(EAGAIN)) {
        avcodec_flush_buffers(videoCodecContext);
      }
    }
    while (avcodec_receive_frame(videoCodecContext, frame) == 0) {
      const AVPixFmtDescriptor *desc =
          av_pix_fmt_desc_get((AVPixelFormat)(frame->format));
      int bufferSize = av_image_get_buffer_size((AVPixelFormat)frame->format,
                                                frame->width, frame->height, 1);
      spdlog::debug("VideoFrame: {}x{}x{} pixfmt:{} key:{} interlace:{} "
                    "tff:{} codecContext->field_order:?? pts:{} "
                    "stream.timebase:{} bufferSize:{}",
                    frame->width, frame->height, frame->ch_layout.nb_channels,
                    frame->format, frame->flags & AV_FRAME_FLAG_KEY,
                    frame->flags & AV_FRAME_FLAG_INTERLACED,
                    frame->flags & AV_FRAME_FLAG_TOP_FIELD_FIRST, frame->pts,
                    av_q2d(videoStream->time_base), bufferSize);
      if (desc == nullptr) {
        spdlog::debug("desc is NULL");
      } else {
        spdlog::debug(
            "desc name:{} nb_components:{} comp[0].plane:{} .offet:{} "
            "comp[1].plane:{} .offset:{} comp[2].plane:{} .offset:{}",
            desc->name, desc->nb_components, desc->comp[0].plane,
            desc->comp[0].offset, desc->comp[1].plane, desc->comp[1].offset,
            desc->comp[2].plane, desc->comp[2].offset);
      }
      spdlog::debug(
          "buf[0]size:{} buf[1].size:{} buf[2].size:{} buffer_size:{}",
          frame->buf[0]->size, frame->buf[1]->size, frame->buf[2]->size,
          bufferSize);
      if (initPts < 0) {
        initPts = frame->pts;
      }
      frame->time_base.den = videoStream->time_base.den;
      frame->time_base.num = videoStream->time_base.num;

      AVFrame *cloneFrame = nullptr;
      AVPixelFormat srcFormat = (AVPixelFormat)frame->format;
      if (srcFormat == AV_PIX_FMT_YUV420P) {
        cloneFrame = av_frame_clone(frame);
      } else {
        // WebGPU 描画パスは 8bit yuv420p 前提なので、それ以外は変換する
        // （HEVC Main10 / yuv420p10le や 4:2:2 などをここで吸収する）
        if (!swsCtx || swsSrcFormat != srcFormat ||
            swsSrcWidth != frame->width || swsSrcHeight != frame->height) {
          if (swsCtx) {
            sws_freeContext(swsCtx);
          }
          swsCtx = sws_getContext(frame->width, frame->height, srcFormat,
                                  frame->width, frame->height,
                                  AV_PIX_FMT_YUV420P, SWS_BILINEAR, nullptr,
                                  nullptr, nullptr);
          swsSrcFormat = srcFormat;
          swsSrcWidth = frame->width;
          swsSrcHeight = frame->height;
          spdlog::info("sws_getContext: {} {}x{} -> yuv420p",
                       av_get_pix_fmt_name(srcFormat), frame->width,
                       frame->height);
        }
        if (swsCtx) {
          cloneFrame = av_frame_alloc();
          cloneFrame->format = AV_PIX_FMT_YUV420P;
          cloneFrame->width = frame->width;
          cloneFrame->height = frame->height;
          cloneFrame->pts = frame->pts;
          cloneFrame->time_base = frame->time_base;
          cloneFrame->flags = frame->flags;
          if (av_frame_get_buffer(cloneFrame, 0) < 0) {
            spdlog::error("av_frame_get_buffer failed");
            av_frame_free(&cloneFrame);
          } else {
            sws_scale(swsCtx, frame->data, frame->linesize, 0, frame->height,
                      cloneFrame->data, cloneFrame->linesize);
          }
        }
      }
      if (cloneFrame) {
        std::lock_guard<std::mutex> lock(videoFrameMtx);
        videoFrameFound = true;

        videoFrameQueue.push_back(cloneFrame);
      }
    }
    av_packet_free(&ppacket);
  }

  if (swsCtx) {
    sws_freeContext(swsCtx);
  }
  spdlog::debug("freeing videoCodecContext");
  avcodec_free_context(&videoCodecContext);
}

void audioDecoderThreadFunc(bool &terminateFlag) {
  const AVCodec *audioCodec =
      avcodec_find_decoder(audioStreamList[0]->codecpar->codec_id);
  if (audioCodec == nullptr) {
    spdlog::error("No supported decoder for Audio ...");
    return;
  } else {
    spdlog::debug("Audio Decoder created.");
  }
  audioCodecContext = avcodec_alloc_context3(audioCodec);
  if (audioCodecContext == nullptr) {
    spdlog::error("avcodec_alloc_context3 for audio failed");
    return;
  } else {
    spdlog::debug("avcodec_alloc_context3 for audio success.");
  }
  // open codec
  if (avcodec_parameters_to_context(audioCodecContext,
                                    audioStreamList[0]->codecpar) < 0) {
    spdlog::error("avcodec_parameters_to_context failed");
    return;
  }

  if (avcodec_open2(audioCodecContext, audioCodec, nullptr) != 0) {
    spdlog::error("avcodec_open2 failed");
    return;
  }
  spdlog::debug("avcodec for audio open success.");

  // 巻き戻す
  // inputBufferReadIndex = 0;

  AVFrame *frame = av_frame_alloc();

  while (!terminateFlag) {
    AVPacket *ppacket;
    {
      std::unique_lock<std::mutex> lock(audioPacketMtx);
      audioPacketCv.wait(
          lock, [&] { return !audioPacketQueue.empty() || terminateFlag; });
      if (terminateFlag) {
        break;
      }
      ppacket = audioPacketQueue.front();
      audioPacketQueue.pop_front();
    }
    AVPacket &packet = *ppacket;

    int ret = avcodec_send_packet(audioCodecContext, &packet);
    if (ret != 0) {
      spdlog::error("avcodec_send_packet(audio) failed: {} {}", ret,
                    av_err2str(ret));
      // return;
    }
    while (avcodec_receive_frame(audioCodecContext, frame) == 0) {
      spdlog::debug("AudioFrame: format:{} pts:{} frame timebase:{} stream "
                    "timebase:{} buf[0].size:{} buf[1].size:{} nb_samples:{} "
                    "ch:{}",
                    frame->format, frame->pts, av_q2d(frame->time_base),
                    av_q2d(audioStreamList[0]->time_base), frame->buf[0]->size,
                    frame->buf[1]->size, frame->nb_samples,
                    frame->ch_layout.nb_channels);
      if (initPts < 0) {
        initPts = frame->pts;
      }
      frame->time_base = audioStreamList[0]->time_base;
      if (videoFrameFound) {
        AVFrame *cloneFrame = av_frame_clone(frame);
        std::lock_guard<std::mutex> lock(audioFrameMtx);
        audioFrameQueue.push_back(cloneFrame);
      }
    }
    av_packet_free(&ppacket);
  }
  spdlog::debug("freeing videoCodecContext");
  avcodec_free_context(&audioCodecContext);
}

// decoder
void decoderThreadFunc() {
  spdlog::info("Decoder Thread started.");
  resetInternal();
  AVFormatContext *formatContext = nullptr;
  AVIOContext *avioContext = nullptr;
  uint8_t *ibuf = nullptr;
  size_t ibufSize = 64 * 1024;
  size_t requireBufSize = 2 * 1024 * 1024;

  AVFrame *frame = nullptr;

  // probe phase
  {
    // probe
    if (ibuf == nullptr) {
      ibuf = static_cast<uint8_t *>(av_malloc(ibufSize));
    }
    if (avioContext == nullptr) {
      avioContext = avio_alloc_context(ibuf, ibufSize, 0, 0, &read_packet,
                                       nullptr, nullptr);
    }
    if (formatContext == nullptr) {
      formatContext = avformat_alloc_context();
      formatContext->pb = avioContext;
      spdlog::debug("calling avformat_open_input");

      if (avformat_open_input(&formatContext, nullptr, nullptr, nullptr) != 0) {
        spdlog::error("avformat_open_input error");
        return;
      }
      spdlog::debug("open success");
      formatContext->probesize = PROBE_SIZE;
    }

    if (avformat_find_stream_info(formatContext, nullptr) < 0) {
      spdlog::error("avformat_find_stream_info error");
      return;
    }
    spdlog::debug("avformat_find_stream_info success");
    spdlog::debug("nb_streams:{}", formatContext->nb_streams);

    // find video/audio/caption stream
    for (int i = 0; i < (int)formatContext->nb_streams; ++i) {
      spdlog::debug(
          "stream[{}]: tag:{:x} codecName:{} video_delay:{} "
          "dim:{}x{}",
          i, formatContext->streams[i]->codecpar->codec_tag,
          avcodec_get_name(formatContext->streams[i]->codecpar->codec_id),
          formatContext->streams[i]->codecpar->video_delay,
          formatContext->streams[i]->codecpar->width,
          formatContext->streams[i]->codecpar->height);

      if (formatContext->streams[i]->codecpar->codec_type ==
              AVMEDIA_TYPE_VIDEO &&
          videoStream == nullptr) {
        videoStream = formatContext->streams[i];
      }
      if (formatContext->streams[i]->codecpar->codec_type ==
          AVMEDIA_TYPE_AUDIO) {
        audioStreamList.push_back(formatContext->streams[i]);
      }
      if (formatContext->streams[i]->codecpar->codec_type ==
              AVMEDIA_TYPE_SUBTITLE &&
          formatContext->streams[i]->codecpar->codec_id ==
              AV_CODEC_ID_ARIB_CAPTION &&
          captionStream == nullptr) {
        captionStream = formatContext->streams[i];
      }
    }
    if (videoStream == nullptr) {
      spdlog::error("No video stream ...");
      return;
    }
    if (audioStreamList.empty()) {
      spdlog::error("No audio stream ...");
      return;
    }
    spdlog::info("Found video stream index:{} codec:{} dim:{}x{} "
                 "colorspace:{} colorrange:{} delay:{}",
                 videoStream->index,
                 avcodec_get_name(videoStream->codecpar->codec_id),
                 videoStream->codecpar->width, videoStream->codecpar->height,
                 av_color_space_name(videoStream->codecpar->color_space),
                 av_color_range_name(videoStream->codecpar->color_range),
                 videoStream->codecpar->video_delay);
    for (auto &&audioStream : audioStreamList) {
      spdlog::info("Found audio stream index:{} codecID:{} channels:{} "
                   "sample_rate:{}",
                   audioStream->index,
                   avcodec_get_name(audioStream->codecpar->codec_id),
                   audioStream->codecpar->ch_layout.nb_channels,
                   audioStream->codecpar->sample_rate);
    }

    if (captionStream) {
      spdlog::info("Found caption stream index:{} codecID:{}",
                   captionStream->index,
                   avcodec_get_name(captionStream->codecpar->codec_id));
    }

    // codec_id からビデオデコードモードを決定。
    // H.264/HEVC は JS (WebCodecs) HW デコードに振り、MPEG-2 等は従来通り wasm で。
    switch (videoStream->codecpar->codec_id) {
    case AV_CODEC_ID_H264:
      videoDecodeMode = MODE_H264_JS;
      break;
    case AV_CODEC_ID_HEVC:
      videoDecodeMode = MODE_HEVC_JS;
      break;
    default:
      videoDecodeMode = MODE_MPEG2_WASM;
      break;
    }
    videoConfigSent = false;
    spdlog::info("videoDecodeMode={}", (int)videoDecodeMode);
  }

  bool videoTerminateFlag = false;
  bool audioTerminateFlag = false;
  swDecodeFallback = false;
  std::thread videoDecoderThread;
  // HEVC/H.264 でも WebCodecs が再生失敗してフォールバック要求が来た場合に備え、
  // 常に decoder スレッドを起動しておく。JS モード中は packetQueue が JS 側で
  // ドレインされるためスレッドは cv で待機しっぱなしになる。
  videoDecoderThread =
      std::thread([&]() { videoDecoderThreadFunc(videoTerminateFlag); });
  std::thread audioDecoderThread =
      std::thread([&]() { audioDecoderThreadFunc(audioTerminateFlag); });

  // decode phase
  while (!resetedDecoder) {
    if (videoFrameQueue.size() > 30 || videoPacketQueue.size() > 10) {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      continue;
    }
    // decode frames
    if (frame == nullptr) {
      frame = av_frame_alloc();
    }
    AVPacket *ppacket = av_packet_alloc();
    int videoCount = 0;
    int audioCount = 0;
    int ret = av_read_frame(formatContext, ppacket);
    if (ret != 0) {
      spdlog::info("av_read_frame: {} {}", ret, av_err2str(ret));
      continue;
    }
    if (ppacket->stream_index == videoStream->index) {
      AVPacket *clonePacket = av_packet_clone(ppacket);
      {
        std::lock_guard<std::mutex> lock(videoPacketMtx);
        videoPacketQueue.push_back(clonePacket);
        videoPacketCv.notify_all();
      }
    }
    if (audioStreamList.size() > 0 &&
        (ppacket->stream_index ==
         audioStreamList[(int)dualMonoMode % audioStreamList.size()]->index)) {
      AVPacket *clonePacket = av_packet_clone(ppacket);
      {
        std::lock_guard<std::mutex> lock(audioPacketMtx);
        audioPacketQueue.push_back(clonePacket);
        audioPacketCv.notify_all();
      }
    }
    if (ppacket->stream_index == captionStream->index) {
      char buffer[ppacket->size + 2];
      memcpy(buffer, ppacket->data, ppacket->size);
      buffer[ppacket->size + 1] = '\0';
      std::string str = fmt::format("{:02X}", ppacket->data[0]);
      for (int i = 1; i < ppacket->size; i++) {
        str += fmt::format(" {:02x}", ppacket->data[i]);
      }
      spdlog::debug("CaptionPacket received. size: {} data: [{}]",
                    ppacket->size, str);
      if (!captionCallback.isNull()) {
        std::vector<uint8_t> buffer(ppacket->size);
        memcpy(&buffer[0], ppacket->data, ppacket->size);
        {
          std::lock_guard<std::mutex> lock(captionDataMtx);
          int64_t pts = ppacket->pts;
          captionDataQueue.push_back(
              std::make_pair<int64_t, std::vector<uint8_t>>(std::move(pts),
                                                            std::move(buffer)));
        }
      }
    }
    av_packet_free(&ppacket);
  }

  spdlog::debug("decoderThreadFunc breaked.");

  {
    std::lock_guard<std::mutex> lock(videoPacketMtx);
    videoTerminateFlag = true;
    videoPacketCv.notify_all();
  }
  {
    std::lock_guard<std::mutex> lock(audioPacketMtx);
    audioTerminateFlag = true;
    audioPacketCv.notify_all();
  }
  spdlog::debug("join to videoDecoderThread");
  if (videoDecoderThread.joinable()) {
    videoDecoderThread.join();
  }
  spdlog::debug("join to audioDecoderThread");
  audioDecoderThread.join();

  spdlog::debug("freeing avio_context");
  avio_context_free(&avioContext);
  // spdlog::debug("freeing avformat context");
  avformat_free_context(formatContext);

  spdlog::debug("decoderThreadFunc end.");
}

std::thread decoderThread;

void initDecoder() {
  // デコーダスレッド起動
  spdlog::info("Starting decoder thread.");
  decoderThread = std::thread([]() {
    while (true) {
      resetedDecoder = false;
      decoderThreadFunc();
    }
  });

  servicefilter.SetProgramNumberOrIndex(-1);
  servicefilter.SetAudio1Mode(13);
  servicefilter.SetAudio2Mode(7);
  servicefilter.SetCaptionMode(1);
  servicefilter.SetSuperimposeMode(2);
}

SwrContext *swr = nullptr;
uint8_t *swrOutput[2] = {nullptr, nullptr};
int swrOutputSize = 0;
int channel_layout = 0;
int sample_rate = 0;

void decoderMainloop() {
  spdlog::debug("decoderMainloop videoFrameQueue:{} audioFrameQueue:{} "
                "videoPacketQueue:{} audioPacketQueue:{}",
                videoFrameQueue.size(), audioFrameQueue.size(),
                videoPacketQueue.size(), audioPacketQueue.size());

  // JS (WebCodecs) デコードモード: video packet を JS にドレインする。
  if (videoStream && videoDecodeMode != MODE_MPEG2_WASM && !swDecodeFallback) {
    if (!videoConfigSent && !videoConfigCallback.isNull()) {
      auto cfg = emscripten::val::object();
      cfg.set("codec",
              std::string(videoDecodeMode == MODE_H264_JS ? "h264" : "hevc"));
      cfg.set("width", videoStream->codecpar->width);
      cfg.set("height", videoStream->codecpar->height);
      cfg.set("timeBaseNum", videoStream->time_base.num);
      cfg.set("timeBaseDen", videoStream->time_base.den);
      videoConfigCallback(cfg);
      videoConfigSent = true;
    }
    if (!videoChunkCallback.isNull()) {
      while (true) {
        AVPacket *p = nullptr;
        {
          std::lock_guard<std::mutex> lock(videoPacketMtx);
          if (videoPacketQueue.empty())
            break;
          p = videoPacketQueue.front();
          videoPacketQueue.pop_front();
        }
        auto info = emscripten::val::object();
        info.set("data", emscripten::val(emscripten::typed_memory_view<uint8_t>(
                             p->size, p->data)));
        info.set("pts", (double)p->pts);
        bool isKey = (p->flags & AV_PKT_FLAG_KEY) != 0;
        if (!isKey) {
          isKey = packetHasKeyNal(p->data, p->size,
                                  videoDecodeMode == MODE_HEVC_JS);
        }
        info.set("isKey", isKey);
        info.set("timeBaseNum", videoStream->time_base.num);
        info.set("timeBaseDen", videoStream->time_base.den);
        videoChunkCallback(info);
        av_packet_free(&p);
      }
    }
  }

  if (videoStream && !audioStreamList.empty() && !statsCallback.isNull()) {
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now() - startTime);
    auto data = emscripten::val::object();
    data.set("time", duration.count() / 1000.0);
    data.set("VideoFrameQueueSize", videoFrameQueue.size());
    data.set("AudioFrameQueueSize", audioFrameQueue.size());
    data.set("AudioWorkletBufferSize", bufferedAudioSamples);
    data.set("InputBufferSize",
             (inputBufferWriteIndex - inputBufferReadIndex) / 1000000.0);
    data.set("CaptionDataQueueSize",
             captionStream ? captionDataQueue.size() : 0);
    statsBuffer.push_back(std::move(data));
    if (statsBuffer.size() >= 6) {
      auto statsArray = emscripten::val::array();
      for (int i = 0; i < statsBuffer.size(); i++) {
        statsArray.set(i, statsBuffer[i]);
      }
      statsBuffer.clear();
      statsCallback(statsArray);
    }
  }

  // time_base が 0/0 な不正フレームが入ってたら捨てる
  AVFrame *currentFrame = nullptr;
  {
    std::lock_guard<std::mutex> lock(videoFrameMtx);
    while (!videoFrameQueue.empty()) {
      AVFrame *frame = videoFrameQueue.front();
      if (frame->time_base.den == 0 || frame->time_base.num == 0) {
        videoFrameQueue.pop_front();
        av_frame_free(&frame);
      } else {
        currentFrame = frame;
        break;
      }
    }
  }
  AVFrame *audioFrame = nullptr;
  {
    std::lock_guard<std::mutex> lock(audioFrameMtx);
    while (!audioFrameQueue.empty()) {
      AVFrame *frame = audioFrameQueue.front();
      if (frame->time_base.den == 0 || frame->time_base.num == 0) {
        audioFrameQueue.pop_front();
        av_frame_free(&frame);
      } else {
        audioFrame = frame;
        break;
      }
    }
  }

  static int loopCount = 0;
  loopCount++;
  if (loopCount % 120 == 0) {
    spdlog::info("mainloop currentFrame={} audioFrame={} vQ={} aQ={}",
                 currentFrame ? "yes" : "NO",
                 audioFrame ? "yes" : "NO",
                 videoFrameQueue.size(), audioFrameQueue.size());
  }
  if (currentFrame && audioFrame) {
    // 次のVideoFrameをまずは見る（条件を満たせばpopする）
    // AudioFrameは完全に見るだけ
    // spdlog::info("found Current Frame {}x{} bufferSize:{}",
    // currentFrame->width,
    //              currentFrame->height, bufferSize);
    spdlog::debug(
        "VideoFrame@mainloop pts:{} time_base:{} {}/{} AudioQueueSize:{}",
        currentFrame->pts, av_q2d(currentFrame->time_base),
        currentFrame->time_base.num, currentFrame->time_base.den,
        audioFrameQueue.size());

    // WindowSize確認＆リサイズ
    // TODO:
    // if (ww != videoStream->codecpar->width ||
    //     wh != videoStream->codecpar->height) {
    //   set_style(videoStream->codecpar->width);
    // }

    // VideoとAudioのPTSをクロックから時間に直す
    // TODO: クロック一回転したときの処理
    double videoPtsTime = currentFrame->pts * av_q2d(currentFrame->time_base);
    double audioPtsTime = audioFrame->pts * av_q2d(audioFrame->time_base);

    // 上記から推定される、現在再生している音声のPTS（時間）
    // double estimatedAudioPlayTime =
    //     audioPtsTime - (double)queuedSize / ctx.openedAudioSpec.freq;
    double estimatedAudioPlayTime =
        audioPtsTime - (double)bufferedAudioSamples /
                           audioStreamList[0]->codecpar->sample_rate;

    // 1フレーム分くらいはズレてもいいからこれでいいか。フレーム真面目に考えると良くわからない。
    bool showFlag = estimatedAudioPlayTime > videoPtsTime;
    static int showLogCount = 0;
    if (++showLogCount % 60 == 0) {
      spdlog::info("show? videoPts={:.3f} audioPts={:.3f} estAudio={:.3f} buf={} sr={} show={}",
                   videoPtsTime, audioPtsTime, estimatedAudioPlayTime,
                   bufferedAudioSamples, audioStreamList[0]->codecpar->sample_rate,
                   showFlag);
    }

    // リップシンク条件を満たしてたらVideoFrame再生
    if (showFlag) {
      {
        std::lock_guard<std::mutex> lock(videoFrameMtx);
        videoFrameQueue.pop_front();
      }
      double timestamp =
          currentFrame->pts * av_q2d(currentFrame->time_base) * 1000000;

      drawWebGpu(currentFrame);

      av_frame_free(&currentFrame);
    }
  }

  if (!captionCallback.isNull() && audioFrame) {
    while (captionDataQueue.size() > 0) {
      std::pair<int64_t, std::vector<uint8_t>> p;
      {
        std::lock_guard<std::mutex> lock(captionDataMtx);
        p = std::move(captionDataQueue.front());
        captionDataQueue.pop_front();
      }
      double pts = (double)p.first;
      std::vector<uint8_t> &buffer = p.second;
      double ptsTime = pts * av_q2d(captionStream->time_base);

      // AudioFrameは完全に見るだけ
      // VideoとAudioのPTSをクロックから時間に直す
      // TODO: クロック一回転したときの処理
      double audioPtsTime = audioFrame->pts * av_q2d(audioFrame->time_base);

      // 上記から推定される、現在再生している音声のPTS（時間）
      // double estimatedAudioPlayTime =
      //     audioPtsTime - (double)queuedSize / ctx.openedAudioSpec.freq;
      // 0除算を避けるためsample_rateがおかしいときはAudioのPTSをそのまま返す
      int sampleRate = audioStreamList[0]->codecpar->sample_rate;
      double estimatedAudioPlayTime =
          sampleRate ? audioPtsTime - (double)bufferedAudioSamples / sampleRate
                     : audioPtsTime;

      auto data = emscripten::val(
          emscripten::typed_memory_view<uint8_t>(buffer.size(), &buffer[0]));
      captionCallback(pts, ptsTime - estimatedAudioPlayTime, data);
    }
  }

  // AudioFrameはVideoFrame処理でのPTS参照用に1個だけキューに残す
  while (audioFrameQueue.size() > 1) {
    AVFrame *frame = nullptr;
    {
      std::lock_guard<std::mutex> lock(audioFrameMtx);
      frame = audioFrameQueue.front();
      audioFrameQueue.pop_front();
    }
    spdlog::debug("AudioFrame@mainloop pts:{} time_base:{} nb_samples:{} ch:{}",
                  frame->pts, av_q2d(frame->time_base), frame->nb_samples,
                  frame->ch_layout.nb_channels);

    if (frame->ch_layout.nb_channels != 2) {
      if (!swr || channel_layout != frame->ch_layout.nb_channels ||
          sample_rate != frame->sample_rate) {
        spdlog::info("SWR {}: sample_rate:{}->{} layout:{}->{}",
                     swr ? "Changed" : "Initialized", sample_rate,
                     frame->sample_rate, channel_layout,
                     frame->ch_layout.nb_channels);
        channel_layout = frame->ch_layout.nb_channels;
        sample_rate = frame->sample_rate;
        if (swr) {
          swr_free(&swr);
        }
        swr_alloc_set_opts2(&swr,              // we're allocating a new context
                            &frame->ch_layout, // out_ch_layout
                            AV_SAMPLE_FMT_FLTP, // out_sample_fmt
                            48000,              // out_sample_rate
                            &frame->ch_layout,  // in_ch_layout
                            AV_SAMPLE_FMT_FLTP, // in_sample_fmt
                            frame->sample_rate, // in_sample_rate
                            0,                  // log_offset
                            NULL);              // log_ctx

        swr_init(swr);
      }

      int output_linesize;
      int out_samples =
          av_rescale_rnd(swr_get_delay(swr, 48000) + frame->nb_samples, 48000,
                         48000, AV_ROUND_UP);
      if (swrOutputSize != out_samples) {
        if (swrOutput[0]) {
          av_freep(&swrOutput[0]);
        }
        int linesize;
        av_samples_alloc(swrOutput, &linesize, 2, out_samples,
                         AV_SAMPLE_FMT_FLTP, sizeof(float));
        spdlog::info("swr out_samples:{}->{} "
                     "in_samples:{} linesize:{}",
                     swrOutputSize, out_samples, frame->nb_samples, linesize);
        swrOutputSize = out_samples;
      }

      out_samples =
          swr_convert(swr, swrOutput, out_samples,
                      (const uint8_t **)frame->data, frame->nb_samples);

      feedAudioData(reinterpret_cast<float *>(swrOutput[0]),
                    reinterpret_cast<float *>(swrOutput[1]), out_samples);
    } else {
      if (swr) {
        spdlog::info("swr free (now 2ch audio).");
        swr_free(&swr);
      }
      feedAudioData(reinterpret_cast<float *>(frame->data[0]),
                    reinterpret_cast<float *>(frame->data[1]),
                    frame->nb_samples);
    }

    av_frame_free(&frame);
  }
}

void downloadNextRange() {
  emscripten_fetch_attr_t attr;
  emscripten_fetch_attr_init(&attr);
  strcpy(attr.requestMethod, "GET");
  attr.attributes =
      EMSCRIPTEN_FETCH_LOAD_TO_MEMORY | EMSCRIPTEN_FETCH_SYNCHRONOUS;
  std::string range = fmt::format("bytes={}-{}", downloadCount,
                                  downloadCount + donwloadRangeSize - 1);
  const char *headers[] = {"Range", range.c_str(), NULL};
  attr.requestHeaders = headers;

  spdlog::debug("request {} Range: {}", playFileUrl, range);
  emscripten_fetch_t *fetch = emscripten_fetch(&attr, playFileUrl.c_str());
  if (fetch->status == 206) {
    spdlog::debug("fetch success size: {}", fetch->numBytes);
    {
      std::lock_guard<std::mutex> lock(inputBufferMtx);
      if (inputBufferWriteIndex + fetch->numBytes >= MAX_INPUT_BUFFER) {
        size_t remainSize = inputBufferWriteIndex - inputBufferReadIndex;
        memcpy(&inputBuffer[0], &inputBuffer[inputBufferReadIndex], remainSize);
        inputBufferReadIndex = 0;
        inputBufferWriteIndex = remainSize;
      }
      memcpy(&inputBuffer[inputBufferWriteIndex], &fetch->data[0],
             fetch->numBytes);
      inputBufferWriteIndex += fetch->numBytes;
      downloadCount += fetch->numBytes;
      waitCv.notify_all();
    }
  } else {
    spdlog::error("fetch failed URL: {} status code: {}", playFileUrl,
                  fetch->status);
  }
  emscripten_fetch_close(fetch);
}

void downloaderThraedFunc() {
  resetedDownloader = false;
  while (!resetedDownloader) {
    size_t remainSize;
    {
      std::lock_guard<std::mutex> lock(inputBufferMtx);
      remainSize = inputBufferWriteIndex - inputBufferReadIndex;
    }
    if (remainSize < donwloadRangeSize / 2) {
      downloadNextRange();
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
}

void playFile(std::string url) {
  spdlog::info("playFile: {}", url);
  playFileUrl = url;
  downloaderThread = std::thread([]() { downloaderThraedFunc(); });
}
