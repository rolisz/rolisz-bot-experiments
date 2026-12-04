from __future__ import annotations

import unittest

from rolisz_bot.train import wandb_environment


class WandbEnvironmentTests(unittest.TestCase):
    def test_group_tags_and_notes_become_env_vars(self):
        env = wandb_environment(
            {
                "report_to": "wandb",
                "project_name": "rolisz-bot",
                "wandb_group": "gemma4-12b-it",
                "wandb_tags": ["v2", "lora-r16-all"],
                "wandb_notes": "  one epoch  ",
            }
        )
        self.assertEqual(
            env,
            {"WANDB_RUN_GROUP": "gemma4-12b-it", "WANDB_TAGS": "v2,lora-r16-all", "WANDB_NOTES": "one epoch"},
        )

    def test_runs_must_share_the_project_and_have_a_group(self):
        with self.assertRaises(ValueError):
            wandb_environment({"report_to": "wandb", "project_name": "rolisz-bot-gemma", "wandb_group": "x"})
        with self.assertRaises(ValueError):
            wandb_environment({"report_to": "wandb", "project_name": "rolisz-bot"})

    def test_untracked_runs_need_nothing(self):
        self.assertEqual(wandb_environment({"report_to": None}), {})


if __name__ == "__main__":
    unittest.main()
