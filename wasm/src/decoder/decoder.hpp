#pragma once
#include <emscripten/val.h>

extern std::chrono::system_clock::time_point startTime;

void initDecoder();
void decoderMainloop();

emscripten::val getNextInputBuffer(size_t nextSize);
void commitInputData(size_t nextSize);
void setCaptionCallback(emscripten::val callback);
void setStatsCallback(emscripten::val callback);
void setVideoChunkCallback(emscripten::val callback);
void setVideoConfigCallback(emscripten::val callback);
void requestSwDecodeFallback();
void pushDecodedYuvFrame(unsigned int yPtr, int yStride, unsigned int uPtr,
                         int uStride, unsigned int vPtr, int vStride, int width,
                         int height, double pts, int timeBaseNum,
                         int timeBaseDen, int isKey);
void reset();
void playFile(std::string url);
void setDualMonoMode(int mode);
