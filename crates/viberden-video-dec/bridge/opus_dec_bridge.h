// SPDX-License-Identifier: GPL-3.0-or-later
//
// C ABI v1 between viberden-video-dec (Rust) and libavcodec/libswresample for raw Opus packets
// (Horizon OS `hwopus`). Mirrored in src/opus.rs.

#ifndef VIBERDEN_OPUS_DEC_BRIDGE_H
#define VIBERDEN_OPUS_DEC_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#define VR_OPUS_ABI_VERSION 1

// Non-negative status codes; negative values are libavutil AVERROR codes.
#define VR_OPUS_OK 0
#define VR_OPUS_NO_DECODER 4
#define VR_OPUS_BUFFER_TOO_SMALL 5

struct vr_opus_dec;

int32_t vr_opus_abi_version(void);
int32_t vr_opus_open(
    uint32_t sample_rate,
    uint32_t channels,
    uint32_t total_streams,
    uint32_t stereo_streams,
    const uint8_t* mapping,
    size_t mapping_len,
    struct vr_opus_dec** out);
int32_t vr_opus_decode(
    struct vr_opus_dec* dec,
    const uint8_t* pkt,
    size_t pkt_len,
    int32_t reset,
    int16_t* out_i16,
    size_t out_frames_cap,
    uint32_t* out_frames);
void vr_opus_close(struct vr_opus_dec* dec);

#endif
