import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agents.tools import agent


class AgentOperationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.temp_dir.name) / "agent.csv"
        self.log_patch = patch.object(agent, "LOG_FILE", self.log_path)
        self.log_patch.start()
        self.addCleanup(self.log_patch.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def test_create_requires_all_fields_and_waits_for_confirmation(self) -> None:
        class_data = {
            "subject": "Matemática",
            "group": "2A",
            "hours": 2,
            "date": "2026-12-07",
            "class_taught": True,
            "description": "Fracciones",
        }

        staged = agent.execute_tool("create_class", class_data)
        self.assertTrue(staged["confirmation_required"])
        self.assertEqual(staged["preview"], class_data)
        self.assertTrue(
            agent.execute_tool(
                "create_class",
                {key: value for key, value in class_data.items() if key != "date"},
            )["error"]
        )

    def test_log_only_appends(self) -> None:
        original = "registro anterior\n"
        self.log_path.write_text(original, encoding="utf-8")

        agent.log_event("user", "nuevo mensaje")

        self.assertTrue(self.log_path.read_text(encoding="utf-8").startswith(original))

    def test_class_responses_are_rendered_as_ordered_tables(self) -> None:
        record = {
            "class_id": 7,
            "subject": "Matemática",
            "group": "2A",
            "hours": 2,
            "date": "2026-12-07",
            "class_taught": True,
            "description": "Fracciones",
        }

        output = agent._format_response(
            {
                "status": "message",
                "action": "list_classes",
                "message": "Estas son las clases del grupo:",
                "data": [record],
            }
        )

        self.assertIn("| ID | Materia | Grupo | Horas | Fecha | Dictada | Descripción |", output)
        self.assertIn("| 7 | Matemática | 2A | 2 | 2026-12-07 | Sí | Fracciones |", output)
        self.assertNotIn("{", output)

    def test_read_response_shows_api_data_once_without_llm_narration(self) -> None:
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(name="list_groups", arguments="{}"),
        )
        tool_call_message = SimpleNamespace(
            tool_calls=[tool_call],
            content=None,
            model_dump=lambda **_: {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "list_groups", "arguments": "{}"},
                    }
                ],
            },
        )
        final_message = SimpleNamespace(
            tool_calls=None,
            content='{"status":"message","message":"He consultado los grupos: 1A, 2A."}',
            model_dump=lambda **_: {
                "role": "assistant",
                "content": '{"status":"message","message":"He consultado los grupos: 1A, 2A."}',
            },
        )
        responses = [
            SimpleNamespace(choices=[SimpleNamespace(message=tool_call_message)]),
            SimpleNamespace(choices=[SimpleNamespace(message=final_message)]),
        ]
        with (
            patch.object(agent, "call_llm", side_effect=responses),
            patch.object(agent, "execute_tool", return_value=["1A", "2A"]),
        ):
            result, pending = agent._run_llm_turn([])

        output = agent._format_response(result)
        self.assertIsNone(pending)
        self.assertEqual(output.count("1A"), 1)
        self.assertEqual(output.count("2A"), 1)
        self.assertNotIn("He consultado", output)

    def test_empty_read_result_does_not_render_an_empty_table(self) -> None:
        result = agent._read_response("list_classes", [])

        self.assertEqual(result["message"], "No hay clases registradas para ese grupo.")
        self.assertIsNone(result["data"])
        self.assertEqual(agent._format_response(result), result["message"])

    def test_confirmation_preview_is_friendly_and_includes_prompt(self) -> None:
        output = agent._format_response(
            {
                "status": "needs_confirmation",
                "action": "create_class",
                "message": "¿Confirma esta operación? Responda sí o no.",
                "preview": {
                    "subject": "Matemática",
                    "group": "2A",
                    "hours": 2,
                    "date": "2026-12-07",
                    "class_taught": True,
                    "description": "Fracciones",
                },
            }
        )

        self.assertIn("**Registrar una clase**", output)
        self.assertIn("¿Confirma esta operación?", output)
        self.assertIn("Responda sí o no.", output)
        self.assertIn(
            "| Materia | Grupo | Horas | Fecha | Dictada | Descripción |",
            output,
        )
        self.assertIn(
            "| Matemática | 2A | 2 | 2026-12-07 | Sí | Fracciones |",
            output,
        )
        self.assertNotIn("{", output)

    def test_update_verifies_target_and_previews_changes(self) -> None:
        current = {
            "class_id": 7,
            "subject": "Matemática",
            "group": "2A",
            "hours": 2,
            "date": "2026-12-07",
            "class_taught": True,
            "description": "Fracciones",
        }
        with patch.object(agent, "api_request", return_value=[current]) as api_call:
            staged = agent.execute_tool(
                "update_class",
                {"class_id": 7, "lookup_group": "2A", "hours": 3},
            )

        api_call.assert_called_once_with("GET", "/classes?group=2A")
        self.assertTrue(staged["confirmation_required"])
        self.assertEqual(staged["preview"]["before"], current)
        self.assertEqual(staged["preview"]["after"]["hours"], 3)

    def test_declining_confirmation_does_not_commit(self) -> None:
        operation = {
            "tool": "delete_class",
            "arguments": {"class_id": 7},
        }
        pending = {
            "operation": operation,
            "preview": {"class_id": 7},
        }
        confirmation = agent._confirmation_result(
            "needs_confirmation",
            operation,
            pending["preview"],
            "¿Confirma?",
        )
        with (
            patch.object(agent, "_run_llm_turn", return_value=(confirmation, pending)),
            patch.object(agent, "commit_pending_operation") as commit,
            patch("builtins.input", side_effect=["eliminá la clase", "no", "salir"]),
        ):
            agent.run_agent()

        commit.assert_not_called()

    def test_confirming_pending_operation_commits_it(self) -> None:
        operation = {
            "tool": "create_class",
            "arguments": {
                "subject": "Matemática",
                "group": "2A",
                "hours": 2,
                "date": "2026-12-07",
                "class_taught": True,
                "description": "Fracciones",
            },
        }
        pending = {
            "operation": operation,
            "preview": operation["arguments"],
        }
        confirmation = agent._confirmation_result(
            "needs_confirmation",
            operation,
            pending["preview"],
            "¿Confirma?",
        )
        with (
            patch.object(agent, "_run_llm_turn", return_value=(confirmation, pending)),
            patch.object(
                agent,
                "commit_pending_operation",
                return_value={
                    "status": "success",
                    "action": "create_class",
                    "data": {"class_id": 1},
                    "message": "Operación completada.",
                },
            ) as commit,
            patch("builtins.input", side_effect=["registrá la clase", "sí", "salir"]),
        ):
            agent.run_agent()

        commit.assert_called_once_with(operation)


if __name__ == "__main__":
    unittest.main()
