//! Alone in its binary so no other test opens decoders meanwhile.

use viberden_video_dec::{Codec, Decoder, live_decoders};

#[test]
fn closing_a_decoder_releases_it() {
    assert_eq!(live_decoders(), 0);
    {
        let Ok(_first) = Decoder::open(Codec::Av1, 1) else {
            assert_eq!(live_decoders(), 0);
            return;
        };
        {
            let _second = Decoder::open(Codec::H264, 1).unwrap();
            assert_eq!(live_decoders(), 2);
        }
        assert_eq!(live_decoders(), 1);
    }
    assert_eq!(live_decoders(), 0);
}
