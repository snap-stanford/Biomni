"""Offline checks for the TrustedRouter model source."""

import os
import unittest
from unittest.mock import patch

from biomni.llm import get_llm


class TrustedRouterLLMTest(unittest.TestCase):
    def build(self, model, **kwargs):
        """Return the client and the request body it would send."""
        env = {"TRUSTEDROUTER_API_KEY": "tr-key", "OPENAI_API_KEY": "openai-key"}
        with patch.dict(os.environ, env, clear=True):
            llm = get_llm(model, stop_sequences=["</execute>"], **kwargs)
            return llm, llm._get_request_payload("hi", stop=llm.stop)

    def test_prefixed_model_goes_to_trustedrouter(self):
        llm, body = self.build("trustedrouter/z-ai/glm-5.3")
        self.assertEqual(str(llm.root_client.base_url), "https://api.trustedrouter.com/v1/")
        self.assertEqual(llm.root_client.api_key, "tr-key")
        self.assertEqual(body["model"], "z-ai/glm-5.3")
        self.assertEqual(body["stop"], ["</execute>"])

    def test_own_routes_keep_their_prefix(self):
        for kwargs in ({}, {"source": "TrustedRouter"}):
            _, body = self.build("trustedrouter/confidential", **kwargs)
            self.assertEqual(body["model"], "trustedrouter/confidential")

    def test_explicit_source_takes_a_bare_catalog_id(self):
        _, body = self.build("openai/gpt-oss-120b", source="TrustedRouter")
        self.assertEqual(body["model"], "openai/gpt-oss-120b")

    def test_missing_key_never_falls_back_to_the_openai_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai-key"}, clear=True):
            with self.assertRaisesRegex(ValueError, "TRUSTEDROUTER_API_KEY"):
                get_llm("trustedrouter/z-ai/glm-5.3")


if __name__ == "__main__":
    unittest.main()
