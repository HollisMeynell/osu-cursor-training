import unittest

from freeze_v2 import cap, components, profile, split_groups


class FreezeTests(unittest.TestCase):
    def test_transitive_aliases_and_exclusions(self):
        catalog = [{"beatmap_id": bid, "beatmap_md5": digest} for bid, digest in
                   [(1, "A"), (1, "B"), (2, "b"), (3, "c"), (4, "d"), (5, "e")]]
        links = components(catalog)
        self.assertEqual(links["md5:a"], links["beatmap_id:2"])
        old = {"train_map_keys": ["beatmap_id:2"], "val_map_keys": ["md5:c"]}
        result = split_groups(set(links.values()), links, old, {"beatmap_id:4"})
        self.assertEqual([result[links["md5:"+x]] for x in "abcde"],
                         ["train", "train", "validation", "train", "holdout"])

    def test_repeats_and_replay_budget(self):
        group = [dict(score_id=str(i), player=name, group="map", md5="abc", rate=rate, hr=hr)
                 for i, (name, rate, hr) in enumerate([
                     ("a", 1, False), ("a", 1, False), ("b", 1, True), ("c", 1.5, False)])]
        counts = profile(group)
        self.assertEqual(counts["repeated_replays"], 2)
        self.assertEqual(counts["multi_player_maps"], 0)
        self.assertEqual({r["player"] for r in cap(group)}, {"a", "b", "c"})
        self.assertEqual(cap(group), cap(group[::-1]))


if __name__ == "__main__":
    unittest.main()
