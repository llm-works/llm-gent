# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The ``hub`` section of the serve config reaches the hub."""

import pytest
from pydantic import ValidationError

from llm_gent.cli.tools.serve import ServeTool
from llm_gent.hub import HubConfig
from llm_gent.runtime.server.config import HubConfigYAML


pytestmark = pytest.mark.unit


class TestStopTimeout:
    def test_a_configured_one_reaches_the_hub(self):
        assert ServeTool._hub_config(HubConfigYAML(stop_timeout=12.0)).stop_timeout == 12.0

    def test_left_out_it_is_the_hubs_default(self):
        assert ServeTool._hub_config(HubConfigYAML()).stop_timeout == HubConfig().stop_timeout

    def test_zero_is_refused(self):
        with pytest.raises(ValidationError):
            HubConfigYAML(stop_timeout=0)
