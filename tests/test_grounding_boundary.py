"""Exercise the real route with local adversarial drafts and an injected oracle."""
import json
from pathlib import Path
import unittest

import pytest

from fastapi.testclient import TestClient

from courseqa.api import create_app
from courseqa.grounding import Proposal

FIXTURES = json.loads((Path(__file__).resolve().parents[1] /
                       "evaluation/evidence_boundary_cases.json").read_text())
GOLD = {case["question"]: case["gold"] for case in FIXTURES if case["gold"]}
QUOTES = {
    9: "Use `None` as a default and allocate a new list inside the function when a fresh list is required.",
    23: "Use a context manager to close a file when the suite exits, even if reading fails.",
}


def proposal(question, excerpts):
    if question in GOLD:
        quote = QUOTES[GOLD[question][1]]
        for excerpt in excerpts:
            if quote in excerpt.text:
                return Proposal(quote, excerpt.chunk_id)
    # A real, correctly cited but irrelevant line is offered for negatives with hits.
    return Proposal(excerpts[0].text.splitlines()[0], excerpts[0].chunk_id)


def verifier(question, quote, cited):
    gold = GOLD.get(question)
    if gold is None or quote != QUOTES[gold[1]]:
        return False
    filename, span = cited.chunk_id.rsplit(":", 1)
    start, end = map(int, span.split("-"))
    return filename == gold[0] and start <= gold[1] <= gold[2] <= end


class BoundaryTests(unittest.TestCase):
    def test_fixed_six(self):
        with TestClient(create_app(propose=proposal, verify=verifier)) as client:
            for case in FIXTURES:
                with self.subTest(case=case["id"]):
                    r = client.post("/answer", json={"questions":[case["question"]]})
                    self.assertEqual(r.status_code, 200)
                    part = r.json()["parts"][0]
                    self.assertEqual(part["refused"], case["expected"] == "abstain")
                    self.assertEqual(bool(part["citations"]), case["expected"] == "answer")

    def test_mixed_separate_questions(self):
        positive, negative = FIXTURES[-2]["question"], FIXTURES[2]["question"]
        with TestClient(create_app(propose=proposal, verify=verifier)) as client:
            r = client.post("/answer", json={"questions":[positive, negative]})
            self.assertEqual(r.status_code, 200)
            a, b = r.json()["parts"]
            self.assertEqual(a["answer"], QUOTES[23])
            self.assertEqual(b, {"question":negative, "answer":None,"citations":[],"refused":True})

    def test_no_provider_refuses(self):
        with TestClient(create_app()) as client:
            self.assertTrue(client.post("/answer", json={"questions":[next(iter(GOLD))]}).json()["parts"][0]["refused"])

    def test_fake_citation_does_not_reach_verifier(self):
        def must_not_execute(*args):
            self.fail("An invalid citation should not reach the verifier")
        def forged(*args):
            return Proposal(QUOTES[9], "forged.md:1-2")
        with TestClient(create_app(propose=forged, verify=must_not_execute)) as client:
            self.assertTrue(client.post("/answer",json={"questions":[next(iter(GOLD))]}).json()["parts"][0]["refused"])

    def test_verifier_timeout_refuses(self):
        def timeout(*args):
            raise TimeoutError
        with TestClient(create_app(propose=proposal, verify=timeout)) as client:
            self.assertTrue(client.post("/answer",json={"questions":[next(iter(GOLD))]}).json()["parts"][0]["refused"])

    def test_empty_hit_does_not_call_proposer(self):
        def must_not_execute(*args):
            self.fail("No hit should not call the proposal provider")
        with TestClient(create_app(propose=must_not_execute, verify=must_not_execute)) as client:
            self.assertTrue(client.post("/answer",json={"questions":[FIXTURES[1]["question"]]}).json()["parts"][0]["refused"])

    def test_runtime_failure_isolated_to_failing_part(self):
        good = FIXTURES[-2]["question"]
        other = FIXTURES[-1]["question"]

        def unstable(question, excerpts):
            if question == good:
                raise RuntimeError("private provider context")
            return proposal(question, excerpts)

        with TestClient(create_app(propose=unstable, verify=verifier)) as client:
            with self.assertLogs("courseqa.grounding", level="WARNING") as logs:
                r = client.post("/answer", json={"questions":[good, other]})
            self.assertEqual(r.status_code, 200)
            self.assertEqual([p["refused"] for p in r.json()["parts"]], [True, False])
            self.assertNotIn("private provider context", " ".join(logs.output))

    def test_malformed_proposal_is_refused(self):
        def malformed(question, excerpts):
            return Proposal(None, excerpts[0].chunk_id)

        with TestClient(create_app(propose=malformed, verify=verifier)) as client:
            r = client.post("/answer", json={"questions":[next(iter(GOLD))]})
            self.assertTrue(r.json()["parts"][0]["refused"])

    def test_single_compound_question_refuses_if_only_one_claim_supported(self):
        q = "Does a context manager close files when reading fails, and does __aexit__ suppress an exception?"
        positive = FIXTURES[-2]["question"]

        def partial(question, excerpts):
            return proposal(positive, excerpts)

        with TestClient(create_app(propose=partial, verify=verifier)) as client:
            r = client.post("/answer", json={"questions":[q]})
            self.assertEqual(r.json()["parts"], [{"question":q, "answer":None, "citations":[], "refused":True}])

    def test_invalid_part_count_rejected(self):
        with TestClient(create_app()) as client:
            self.assertEqual(client.post("/answer", json={"questions":[]}).status_code, 422)
            self.assertEqual(client.post("/answer", json={"questions":["a"]*5}).status_code, 422)


@pytest.mark.parametrize("error_type", [TypeError, KeyError])
@pytest.mark.parametrize("stage", ["propose", "verify"])
def test_bad_provider_schema_is_isolated_to_one_question(error_type, stage, caplog):
    failing, supported = (case["question"] for case in FIXTURES[-2:])

    def unstable_propose(question, excerpts):
        if stage == "propose" and question == failing:
            raise error_type("private provider payload")
        return proposal(question, excerpts)

    def unstable_verify(question, quote, cited):
        if stage == "verify" and question == failing:
            raise error_type("private provider payload")
        return verifier(question, quote, cited)

    with TestClient(create_app(propose=unstable_propose, verify=unstable_verify),
                    raise_server_exceptions=False) as client:
        with caplog.at_level("WARNING", logger="courseqa.grounding"):
            response = client.post("/answer", json={"questions": [failing, supported]})

    assert response.status_code == 200
    refused, answered = response.json()["parts"]
    assert refused == {"question": failing, "answer": None, "citations": [], "refused": True}
    assert answered["question"] == supported
    assert answered["answer"] == QUOTES[9]
    assert len(answered["citations"]) == 1
    assert answered["refused"] is False
    assert caplog.messages.count(f"Answer provider unavailable: {error_type.__name__}") == 1
    assert "private provider payload" not in caplog.text


if __name__ == "__main__":
    unittest.main()
