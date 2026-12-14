#![no_main]

use libfuzzer_sys::fuzz_target;
use octomap_core::{ColorOcTree, OcTree};

fuzz_target!(|data: &[u8]| {
    // Untrusted `.ot` bytes must never panic when parsed as either OcTree or ColorOcTree.
    if let Ok(tree) = OcTree::from_ot_bytes(data) {
        let reencoded = tree.to_ot_bytes();
        let reparsed = OcTree::from_ot_bytes(&reencoded)
            .expect("re-encoded OcTree .ot must always parse cleanly");
        assert_eq!(tree.len(), reparsed.len());
        assert_eq!(tree.num_leaf_nodes(), reparsed.num_leaf_nodes());
        assert_eq!(reencoded, reparsed.to_ot_bytes());
    }

    if let Ok(ctree) = ColorOcTree::from_ot_bytes(data) {
        let reencoded = ctree.to_ot_bytes();
        let reparsed = ColorOcTree::from_ot_bytes(&reencoded)
            .expect("re-encoded ColorOcTree .ot must always parse cleanly");
        assert_eq!(ctree.len(), reparsed.len());
        assert_eq!(ctree.num_colored_nodes(), reparsed.num_colored_nodes());
        assert_eq!(reencoded, reparsed.to_ot_bytes());
    }
});
