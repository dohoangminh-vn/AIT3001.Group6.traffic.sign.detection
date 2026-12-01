import copy
import unittest

from src.annotation_cleaning import bbox_iou, clean_annotations, cleaning_reports


def records(specs):
    return [{"image_id": image, "category_id": category, "bbox": tuple(map(float, bbox)),
             "source_row": index + 2,
             "row": {"box_id": str(index), "supercategory": f"class{category}", "bbox": str(bbox)}}
            for index, (image, category, bbox) in enumerate(specs)]


class AnnotationCleaningTests(unittest.TestCase):
    def test_medoid_is_original_box_and_exact_duplicates_do_not_add_weight(self):
        source = records([
            (1, 1, [0, 0, 10, 10]), (1, 1, [0, 0, 12, 10]), (1, 1, [0, 0, 14, 10]),
            (1, 1, [0, 0, 10, 10]), (1, 1, [0.0, 0, 10, 10]),
            (1, 2, [0, 0, 10, 10]), (2, 1, [0, 0, 10, 10]),
        ])
        before = copy.deepcopy(source)
        retained, audit, stats = clean_annotations(source, 0.5)
        self.assertEqual([row["row"]["box_id"] for row in retained], ["1", "5", "6"])
        self.assertEqual(stats["near_duplicate_annotations_removed"], 2)
        self.assertEqual(stats["near_duplicate_groups"], 1)
        self.assertEqual(stats["near_duplicate_images"], 1)
        self.assertEqual(len(audit), 4)
        self.assertEqual(sum(row["reason"] == "exact_duplicate" for row in audit), 2)
        self.assertTrue(all(row["kept_box_id"] == "1" for row in audit))
        self.assertTrue(all(row["group_min_iou"] >= 0.5 for row in audit))
        self.assertEqual(len({row["removed_source_row"] for row in audit}), 4)
        self.assertEqual(source, before)
        self.assertEqual(clean_annotations(source, 0.5), (retained, audit, stats))
        tables, samples = cleaning_reports(source, retained, audit, 42)
        self.assertEqual(sum(row["retained_count"] for row in tables["class"]), 3)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples, cleaning_reports(source, retained, audit, 42)[1])

    def test_complete_link_prevents_transitive_merge_and_breaks_ties_by_source_row(self):
        source = records([(1, 1, [x, 0, 10, 10]) for x in (0, 3, 6)])
        self.assertGreaterEqual(bbox_iou(source[0]["bbox"], source[1]["bbox"]), 0.5)
        self.assertGreaterEqual(bbox_iou(source[1]["bbox"], source[2]["bbox"]), 0.5)
        self.assertLess(bbox_iou(source[0]["bbox"], source[2]["bbox"]), 0.5)
        retained, audit, stats = clean_annotations(source, 0.5)
        self.assertEqual([record["row"]["box_id"] for record in retained], ["0", "2"])
        self.assertEqual(audit[0]["removed_box_id"], "1")
        self.assertEqual(stats["near_duplicate_annotations_removed"], 1)

    def test_threshold_is_inclusive_and_classes_images_stay_separate(self):
        source = records([(1, 1, [0, 0, 10, 10]), (1, 1, [0, 0, 5, 10]),
                          (1, 2, [0, 0, 10, 10]), (2, 1, [0, 0, 10, 10])])
        retained, audit, _ = clean_annotations(source, 0.5)
        self.assertEqual(len(retained), 3)
        self.assertEqual(audit[0]["iou_to_kept"], 0.5)
        self.assertEqual(len(clean_annotations(source, 0.50001)[0]), 4)
        self.assertEqual(len(clean_annotations(source, 1)[0]), 4)
        for value in (0, -0.1, 1.1, float("nan"), float("inf"), True, "invalid"):
            with self.subTest(threshold=value), self.assertRaises(ValueError):
                clean_annotations(source, value)


if __name__ == "__main__":
    unittest.main()
