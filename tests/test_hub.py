import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.data.hub_ids import (  # noqa: E402
    is_hub_repo_id,
    sanitize_repo_id,
    validate_repo_id,
    validate_revision,
)


class RepoIdValidationTest(unittest.TestCase):
    """The security boundary: applied before the string ever touches a path."""

    def test_accepts_well_formed_ids(self) -> None:
        for value in (
            "lightwheel/supermarket",
            "Org-1/name_2.v3",
            "  lerobot/pusht  ",
            "a/b",
        ):
            with self.subTest(value):
                self.assertEqual(validate_repo_id(value), value.strip())

    def test_rejects_path_traversal_and_junk(self) -> None:
        bad = [
            "../etc/passwd",
            "org/../x",
            "../../org/name",
            "org/name/../..",
            "/etc/passwd",
            "name",
            "org/",
            "/name",
            "org//name",
            "org/name/extra",
            "",
            "   ",
            ".hidden/name",
            "-org/name",
            "org/name; rm -rf /",
            "org/name && curl evil.sh",
            "org/name$(id)",
            "org/`id`",
            "org/name\nother/name",
            "org name/x",
            None,
            123,
            ["org/name"],
        ]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_repo_id(value)

    def test_revision_validation(self) -> None:
        self.assertIsNone(validate_revision(None))
        self.assertIsNone(validate_revision("  "))
        self.assertEqual(validate_revision("v3.0"), "v3.0")
        self.assertEqual(validate_revision("user/feature"), "user/feature")
        for bad in ("../v3", "v3/../..", "-v3", "$(id)", "a" * 200, 3.0):
            with self.subTest(bad), self.assertRaises(ValueError):
                validate_revision(bad)

    def test_local_ids_are_not_hub_ids(self) -> None:
        self.assertTrue(is_hub_repo_id("lightwheel/supermarket"))
        self.assertFalse(is_hub_repo_id("local/lerobot_dataset"))
        self.assertFalse(is_hub_repo_id("../etc/passwd"))
        self.assertFalse(is_hub_repo_id(None))


class SanitizeRepoIdTest(unittest.TestCase):
    def test_is_a_single_path_segment(self) -> None:
        slug = sanitize_repo_id("lightwheel/supermarket")
        self.assertNotIn("/", slug)
        self.assertNotIn("\\", slug)
        self.assertNotIn("..", slug)
        self.assertTrue(slug.startswith("lightwheel__supermarket-"))

    def test_revision_changes_the_slug(self) -> None:
        """A pinned revision must not clobber the default-branch cache entry."""
        default = sanitize_repo_id("lightwheel/supermarket")
        pinned = sanitize_repo_id("lightwheel/supermarket", "v3.0")
        other = sanitize_repo_id("lightwheel/supermarket", "v3.1")
        self.assertNotEqual(default, pinned)
        self.assertNotEqual(pinned, other)
        self.assertEqual(pinned, sanitize_repo_id("lightwheel/supermarket", "v3.0"))

    def test_distinct_repos_never_collide(self) -> None:
        self.assertNotEqual(
            sanitize_repo_id("a/b-c"),
            sanitize_repo_id("a-b/c"),
        )

    def test_validates_before_slugging(self) -> None:
        with self.assertRaises(ValueError):
            sanitize_repo_id("../etc/passwd")



if __name__ == "__main__":
    unittest.main()
