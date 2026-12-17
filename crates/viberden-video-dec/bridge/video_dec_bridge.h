// SPDX-License-Identifier: GPL-3.0-or-later
//
// C ABI v1 between viberden-video-dec (Rust) and libavcodec. Mirrored in src/ffi.rs.

#ifndef VIBERDEN_VIDEO_DEC_BRIDGE_H
#define VIBERDEN_VIDEO_DEC_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#define VR_DEC_ABI_VERSION 2

// Non-negative results of vr_dec_send / vr_dec_receive; negative values are AVERROR codes.
#define VR_DEC_FRAME 0
#define VR_DEC_NEED_INPUT 1
#define VR_DEC_END 2
#define VR_DEC_FULL 3
// vr_dec_open: the linked libavcodec has no decoder of that name.
#define VR_DEC_NO_DECODER 4

#define VR_FMT_UNSUPPORTED 0
#define VR_FMT_YUV420P 1
#define VR_FMT_NV12 2
#define VR_FMT_YUV420P10 3

struct vr_dec;

// One decoded picture, valid until the next vr_dec_receive / vr_dec_flush / vr_dec_close.
struct vr_frame {
    const uint8_t* planes[3];
    int32_t strides[3];
    int32_t width;
    int32_t height;
    int32_t format;
    int32_t av_format;
    int64_t pts;
    int32_t full_range;
};

int32_t vr_dec_abi_version(void);
const char* vr_dec_backend_version(void);
int32_t vr_dec_open(const char* codec_name, int32_t threads, struct vr_dec** out);
int32_t vr_dec_send(struct vr_dec* dec, const uint8_t* data, size_t len, int64_t pts);
int32_t vr_dec_receive(struct vr_dec* dec, struct vr_frame* out);
void vr_dec_flush(struct vr_dec* dec);
void vr_dec_close(struct vr_dec* dec);
int32_t vr_dec_strerror(int32_t err, char* buf, size_t len);

#endif
