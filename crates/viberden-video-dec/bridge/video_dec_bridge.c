// SPDX-License-Identifier: GPL-3.0-or-later
//
// Thin C ABI over libavcodec for viberden-video-dec. Rust never sees an FFmpeg struct: the
// layouts of AVPacket/AVFrame change between FFmpeg majors, so they stay on this side of the
// boundary, compiled against the headers of the libraries being linked.

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <libavcodec/avcodec.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/opt.h>
#include <libavutil/pixfmt.h>

#include "video_dec_bridge.h"

struct vr_dec {
    AVCodecContext* ctx;
    AVPacket* packet;
    AVFrame* frame;
};

int32_t vr_dec_abi_version(void) {
    return VR_DEC_ABI_VERSION;
}

const char* vr_dec_backend_version(void) {
    return av_version_info();
}

int32_t vr_dec_open(const char* codec_name, int32_t threads, struct vr_dec** out) {
    if (codec_name == NULL || out == NULL) {
        return AVERROR(EINVAL);
    }
    *out = NULL;
    const AVCodec* codec = avcodec_find_decoder_by_name(codec_name);
    if (codec == NULL) {
        return VR_DEC_NO_DECODER;
    }
    struct vr_dec* dec = av_mallocz(sizeof(*dec));
    if (dec == NULL) {
        return AVERROR(ENOMEM);
    }
    dec->ctx = avcodec_alloc_context3(codec);
    dec->packet = av_packet_alloc();
    dec->frame = av_frame_alloc();
    if (dec->ctx == NULL || dec->packet == NULL || dec->frame == NULL) {
        vr_dec_close(dec);
        return AVERROR(ENOMEM);
    }
    dec->ctx->thread_count = threads;
    if (threads != 1) {
        // Enable multi-core slice/tile decoding (including libdav1d AV1 tiles) without adding
        // multi-frame reordering latency that stalls single-frame guest decoder pumps.
        dec->ctx->flags |= AV_CODEC_FLAG_LOW_DELAY;
        dec->ctx->thread_type &= ~FF_THREAD_FRAME;
        if (strcmp(codec_name, "libdav1d") == 0) {
            av_opt_set_int(dec->ctx->priv_data, "max_frame_delay", 1, 0);
        }
    }
    int err = avcodec_open2(dec->ctx, codec, NULL);
    if (err < 0) {
        vr_dec_close(dec);
        return err;
    }
    *out = dec;
    return 0;
}

int32_t vr_dec_send(struct vr_dec* dec, const uint8_t* data, size_t len, int64_t pts) {
    if (dec == NULL || len > (size_t)INT32_MAX) {
        return AVERROR(EINVAL);
    }
    if (len == 0) {
        // Drain: no more input; remaining frames come out of vr_dec_receive. Draining an
        // already draining decoder reports AVERROR_EOF, which changes nothing: success.
        int err = avcodec_send_packet(dec->ctx, NULL);
        return err == AVERROR_EOF ? 0 : err;
    }
    av_packet_unref(dec->packet);
    // A packet without `buf` is not reference counted, so libavcodec copies the bytes and the
    // caller's buffer is free again when this returns.
    dec->packet->data = (uint8_t*)data;
    dec->packet->size = (int)len;
    dec->packet->pts = pts;
    int err = avcodec_send_packet(dec->ctx, dec->packet);
    dec->packet->data = NULL;
    dec->packet->size = 0;
    if (err == AVERROR(EAGAIN)) {
        return VR_DEC_FULL;
    }
    return err;
}

int32_t vr_dec_receive(struct vr_dec* dec, struct vr_frame* out) {
    if (dec == NULL || out == NULL) {
        return AVERROR(EINVAL);
    }
    memset(out, 0, sizeof(*out));
    av_frame_unref(dec->frame);
    int err = avcodec_receive_frame(dec->ctx, dec->frame);
    if (err == AVERROR(EAGAIN)) {
        return VR_DEC_NEED_INPUT;
    }
    if (err == AVERROR_EOF) {
        return VR_DEC_END;
    }
    if (err < 0) {
        return err;
    }
    const AVFrame* f = dec->frame;
    for (int i = 0; i < 3; ++i) {
        out->planes[i] = f->data[i];
        out->strides[i] = f->linesize[i];
    }
    out->width = f->width;
    out->height = f->height;
    out->pts = f->pts;
    out->full_range = f->color_range == AVCOL_RANGE_JPEG || f->format == AV_PIX_FMT_YUVJ420P;
    out->av_format = f->format;
    switch (f->format) {
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUVJ420P:
        out->format = VR_FMT_YUV420P;
        break;
    case AV_PIX_FMT_NV12:
        out->format = VR_FMT_NV12;
        break;
    case AV_PIX_FMT_YUV420P10LE:
        out->format = VR_FMT_YUV420P10;
        break;
    default:
        out->format = VR_FMT_UNSUPPORTED;
        break;
    }
    return VR_DEC_FRAME;
}

void vr_dec_flush(struct vr_dec* dec) {
    if (dec != NULL) {
        av_frame_unref(dec->frame);
        avcodec_flush_buffers(dec->ctx);
    }
}

void vr_dec_close(struct vr_dec* dec) {
    if (dec == NULL) {
        return;
    }
    av_frame_free(&dec->frame);
    av_packet_free(&dec->packet);
    avcodec_free_context(&dec->ctx);
    av_free(dec);
}

int32_t vr_dec_strerror(int32_t err, char* buf, size_t len) {
    if (buf == NULL || len == 0) {
        return AVERROR(EINVAL);
    }
    return av_strerror(err, buf, len);
}
