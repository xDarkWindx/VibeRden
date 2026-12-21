// SPDX-License-Identifier: GPL-3.0-or-later
//
// Thin C ABI over libavcodec's native Opus decoder + libswresample for Horizon OS `hwopus`.
// Builds an RFC 7845 OpusHead extradata header (family 0 for single-stream, family 255 for
// multi-stream with caller channel mapping) so raw Switch Opus packets decode directly to
// interleaved signed 16-bit PCM at the requested sample rate (8/12/16/24/48 kHz).

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <libavcodec/avcodec.h>
#include <libavutil/channel_layout.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/mem.h>
#include <libavutil/samplefmt.h>
#include <libswresample/swresample.h>

#include "opus_dec_bridge.h"

struct vr_opus_dec {
    AVCodecContext* ctx;
    AVPacket* packet;
    AVFrame* frame;
    SwrContext* swr;
    int32_t target_sample_rate;
    int32_t channels;
    int32_t swr_in_rate;
    int32_t swr_in_fmt;
};

static int is_valid_opus_sample_rate(uint32_t sr) {
    return sr == 8000u || sr == 12000u || sr == 16000u || sr == 24000u || sr == 48000u;
}

static void write_u16_le(uint8_t* dst, uint16_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void write_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static int16_t float_to_i16(float sample) {
    // Guard against NaN before clamping and float-to-int conversion.
    if (!(sample == sample)) {
        return 0;
    }
    float scaled = sample * 32768.0f;
    if (scaled >= 32767.0f) {
        return 32767;
    }
    if (scaled <= -32768.0f) {
        return -32768;
    }
    int32_t q = (int32_t)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
    if (q > 32767) {
        return 32767;
    }
    if (q < -32768) {
        return -32768;
    }
    return (int16_t)q;
}

int32_t vr_opus_abi_version(void) {
    return VR_OPUS_ABI_VERSION;
}

int32_t vr_opus_open(
    uint32_t sample_rate,
    uint32_t channels,
    uint32_t total_streams,
    uint32_t stereo_streams,
    const uint8_t* mapping,
    size_t mapping_len,
    struct vr_opus_dec** out) {
    if (out == NULL || !is_valid_opus_sample_rate(sample_rate)) {
        return AVERROR(EINVAL);
    }
    *out = NULL;
    if (channels == 0u || channels > 255u) {
        return AVERROR(EINVAL);
    }
    int is_multi = (mapping != NULL);
    if (!is_multi) {
        if (channels > 2u) {
            return AVERROR(EINVAL);
        }
    } else {
        if (mapping_len < (size_t)channels || total_streams == 0u || total_streams > 255u ||
            stereo_streams > total_streams || total_streams + stereo_streams > 255u) {
            return AVERROR(EINVAL);
        }
    }

    const AVCodec* codec = avcodec_find_decoder(AV_CODEC_ID_OPUS);
    if (codec == NULL) {
        return VR_OPUS_NO_DECODER;
    }

    struct vr_opus_dec* dec = av_mallocz(sizeof(*dec));
    if (dec == NULL) {
        return AVERROR(ENOMEM);
    }
    dec->ctx = avcodec_alloc_context3(codec);
    dec->packet = av_packet_alloc();
    dec->frame = av_frame_alloc();
    dec->target_sample_rate = (int32_t)sample_rate;
    dec->channels = (int32_t)channels;
    dec->swr_in_fmt = -1;
    if (dec->ctx == NULL || dec->packet == NULL || dec->frame == NULL) {
        vr_opus_close(dec);
        return AVERROR(ENOMEM);
    }

    // Build RFC 7845 OpusHead extradata.
    size_t extra_len = is_multi ? (21u + (size_t)channels) : 19u;
    uint8_t* extra = av_mallocz(extra_len + AV_INPUT_BUFFER_PADDING_SIZE);
    if (extra == NULL) {
        vr_opus_close(dec);
        return AVERROR(ENOMEM);
    }
    memcpy(extra, "OpusHead", 8u);
    extra[8] = 1u;                 // OpusHead version 1
    extra[9] = (uint8_t)channels;  // Output channel count
    write_u16_le(extra + 10, 0u);  // pre_skip = 0 (raw HOS hwopus packets)
    write_u32_le(extra + 12, 48000u);
    write_u16_le(extra + 16, 0u);  // output gain = 0 dB
    if (!is_multi) {
        extra[18] = 0u; // Channel mapping family 0 (mono / stereo)
    } else {
        extra[18] = 255u; // Discrete channel mapping table (no Vorbis reordering)
        extra[19] = (uint8_t)total_streams;
        extra[20] = (uint8_t)stereo_streams;
        memcpy(extra + 21, mapping, (size_t)channels);
    }
    dec->ctx->extradata = extra;
    dec->ctx->extradata_size = (int)extra_len;
    dec->ctx->thread_count = 1;

    int err = avcodec_open2(dec->ctx, codec, NULL);
    if (err < 0) {
        vr_opus_close(dec);
        return err;
    }
    *out = dec;
    return VR_OPUS_OK;
}

static int ensure_swr(struct vr_opus_dec* dec, const AVFrame* f) {
    if (dec->swr != NULL && dec->swr_in_rate == f->sample_rate && dec->swr_in_fmt == f->format) {
        return 0;
    }
    swr_free(&dec->swr);
    AVChannelLayout layout;
    memset(&layout, 0, sizeof(layout));
    int err = av_channel_layout_copy(&layout, &f->ch_layout);
    if (err < 0) {
        return err;
    }
    err = swr_alloc_set_opts2(
        &dec->swr,
        &layout,
        AV_SAMPLE_FMT_S16,
        dec->target_sample_rate,
        &layout,
        (enum AVSampleFormat)f->format,
        f->sample_rate,
        0,
        NULL);
    av_channel_layout_uninit(&layout);
    if (err < 0) {
        return err;
    }
    err = swr_init(dec->swr);
    if (err < 0) {
        swr_free(&dec->swr);
        return err;
    }
    dec->swr_in_rate = f->sample_rate;
    dec->swr_in_fmt = f->format;
    return 0;
}

int32_t vr_opus_decode(
    struct vr_opus_dec* dec,
    const uint8_t* pkt,
    size_t pkt_len,
    int32_t reset,
    int16_t* out_i16,
    size_t out_frames_cap,
    uint32_t* out_frames) {
    if (dec == NULL || pkt == NULL || pkt_len == 0u || pkt_len > (size_t)INT32_MAX ||
        out_i16 == NULL || out_frames == NULL) {
        return AVERROR(EINVAL);
    }
    *out_frames = 0u;

    if (reset != 0) {
        avcodec_flush_buffers(dec->ctx);
        if (dec->swr != NULL) {
            swr_close(dec->swr);
            int rerr = swr_init(dec->swr);
            if (rerr < 0) {
                return rerr;
            }
        }
    }

    av_packet_unref(dec->packet);
    dec->packet->data = (uint8_t*)pkt;
    dec->packet->size = (int)pkt_len;
    int err = avcodec_send_packet(dec->ctx, dec->packet);
    dec->packet->data = NULL;
    dec->packet->size = 0;
    if (err < 0) {
        return err;
    }

    size_t written_frames = 0u;
    for (;;) {
        av_frame_unref(dec->frame);
        err = avcodec_receive_frame(dec->ctx, dec->frame);
        if (err == AVERROR(EAGAIN) || err == AVERROR_EOF) {
            break;
        }
        if (err < 0) {
            return err;
        }
        const AVFrame* f = dec->frame;
        if (f->nb_samples <= 0 || f->ch_layout.nb_channels != dec->channels) {
            return AVERROR_INVALIDDATA;
        }

        size_t remaining_cap = out_frames_cap - written_frames;
        int16_t* dst = out_i16 + written_frames * (size_t)dec->channels;

        if (f->sample_rate == dec->target_sample_rate && f->format == AV_SAMPLE_FMT_FLTP) {
            size_t n = (size_t)f->nb_samples;
            if (n > remaining_cap) {
                av_frame_unref(dec->frame);
                return VR_OPUS_BUFFER_TOO_SMALL;
            }
            size_t chs = (size_t)dec->channels;
            for (size_t ch = 0u; ch < chs; ++ch) {
                const float* src = (const float*)f->extended_data[ch];
                if (src == NULL) {
                    av_frame_unref(dec->frame);
                    return AVERROR_INVALIDDATA;
                }
                for (size_t s = 0u; s < n; ++s) {
                    dst[s * chs + ch] = float_to_i16(src[s]);
                }
            }
            written_frames += n;
        } else {
            int serr = ensure_swr(dec, f);
            if (serr < 0) {
                av_frame_unref(dec->frame);
                return serr;
            }
            if (f->sample_rate <= 0) {
                av_frame_unref(dec->frame);
                return AVERROR_INVALIDDATA;
            }
            // Exact floor output frame count for HOS rates (8/12/16/24/48 kHz dividing 48 kHz);
            // swr_convert strictly respects `swr_cap` so exact-sized guest buffers never spuriously
            // fail due to swr_get_out_samples()'s conservative filter-margin upper bound.
            size_t min_needed =
                ((size_t)f->nb_samples * (size_t)dec->target_sample_rate) / (size_t)f->sample_rate;
            if (min_needed > remaining_cap) {
                av_frame_unref(dec->frame);
                return VR_OPUS_BUFFER_TOO_SMALL;
            }
            int swr_cap = remaining_cap > (size_t)INT32_MAX ? INT32_MAX : (int)remaining_cap;
            uint8_t* out_planes[1] = { (uint8_t*)dst };
            int out_n = swr_convert(
                dec->swr,
                out_planes,
                swr_cap,
                (const uint8_t* const*)f->extended_data,
                f->nb_samples);
            if (out_n < 0) {
                av_frame_unref(dec->frame);
                return out_n;
            }
            written_frames += (size_t)out_n;
        }
    }

    if (written_frames > (size_t)UINT32_MAX) {
        return AVERROR(ERANGE);
    }
    *out_frames = (uint32_t)written_frames;
    return VR_OPUS_OK;
}

void vr_opus_close(struct vr_opus_dec* dec) {
    if (dec == NULL) {
        return;
    }
    swr_free(&dec->swr);
    av_frame_free(&dec->frame);
    av_packet_free(&dec->packet);
    avcodec_free_context(&dec->ctx);
    av_free(dec);
}
