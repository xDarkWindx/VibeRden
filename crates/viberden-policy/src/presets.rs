//! The set of policies that a game runs with unless the player, the profile of the game or the
//! command line says otherwise. The table of `registry.rs` stays exact: it is the oracle.

/// The fastest set measured, under a profile of the game and under what the player chose.
/// `cpu_backend` is not here: which one a build has is its own matter.
/// Measured in `docs/tasks/switch2-60fps.md` on an RX 9070 XT; a run on NVIDIA is still to come.
pub const FAST_PRESET: &[(&str, &str)] = &[
    ("gpu_threading", "split"),
    ("gpu_front_back", "on"),
    ("gpu_data_image", "on"),
    ("gpu_residency", "resident"),
    ("producer_cpu_write", "overlay"),
    ("ungated_inline_writes", "on"),
    ("constants_ahead", "on"),
    ("list_indirect", "on"),
    ("readback_eager", "history"),
    ("page_rewatch", "learned"),
    ("fastmem_fault_site", "by-cause"),
    ("cpu_accuracy", "fast"),
    ("cpu_threading", "multicore"),
    ("cpu_cold_code", "interpret"),
    ("feedback_barrier", "general"),
    ("astc_decode", "gpu"),
    ("image_alias", "gpu"),
    ("image_to_buffer", "forget"),
    ("gpu_pointer_read", "known"),
    ("heap_texture_read", "known"),
    ("video_decode", "ahead"),
    // The GPU of a phone is never far from busy, and the dispatches that hold its clock cost it a
    // sixth of the frames (Adreno 640, Echoes of Wisdom: 25 FPS with them, 29 without).
    #[cfg(not(target_os = "android"))]
    ("gpu_clock", "held"),
    ("unmapped_access", "zero"),
];

#[cfg(test)]
mod tests {
    use super::FAST_PRESET;
    use crate::registry::{PolicyId, PolicySet};
    use crate::spec::PolicyOrigin;

    #[test]
    fn the_fast_preset_names_modes_that_exist_and_measures_validly() {
        let fast = PolicySet::fast();
        for &(name, mode) in FAST_PRESET {
            let id = PolicyId::from_name(name).unwrap();
            assert_eq!(fast.mode_name(id), mode, "{name}");
            assert_eq!(fast.origin(id), PolicyOrigin::Preset, "{name}");
            assert_ne!(
                mode,
                id.exact_mode().name,
                "{name} is what it is without the preset"
            );
        }
        let given = PolicyId::ALL
            .iter()
            .filter(|&&id| fast.origin(id) == PolicyOrigin::Preset);
        assert_eq!(given.count(), FAST_PRESET.len());
        assert!(fast.is_benchmark_compatible());
        assert_eq!(fast.safe_downgrades(), 0);
    }

    #[test]
    fn a_profile_of_the_game_and_the_player_win_over_the_preset() {
        let profile = |mode: &str| vec![(String::from("image_to_buffer"), String::from(mode))];
        let id = PolicyId::ImageToBuffer;
        let mut set = PolicySet::fast();
        assert_eq!(set.apply_profile(&profile("land")).len(), 0);
        assert_eq!(
            (set.mode_name(id), set.origin(id)),
            ("land", PolicyOrigin::TitleProfile)
        );
        // The rest of the preset stays.
        assert_eq!(set.mode_name(PolicyId::ImageAlias), "gpu");

        let chosen = PolicySet::fast().overridden(Some("image_to_buffer=land,image_alias=land"));
        assert_eq!(chosen.problems.len(), 0);
        let mut set = chosen.effective;
        assert_eq!(set.apply_profile(&profile("forget")).len(), 0);
        assert_eq!(
            (set.mode_name(id), set.origin(id)),
            ("land", PolicyOrigin::EnvOrCli)
        );
        assert_eq!(set.mode_name(PolicyId::ImageAlias), "land");
        assert_eq!(set.mode_name(PolicyId::GpuThreading), "split");
        let unknown = PolicySet::fast().overridden(Some("image_alias=maybe"));
        assert_eq!(unknown.problems.len(), 1);
    }
}
