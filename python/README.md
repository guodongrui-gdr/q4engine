# Q4Engine Python client

Use `q4engine_client` with a running [Q4Engine server](https://github.com/guodongrui-gdr/q4engine). The client requires Python 3.10 or later and uses only the standard library. The package contains no server binaries or model weights.

Install from the root of the source checkout with `python3 -m pip install .`. Start the server on port 31004 and set `Q4_API_KEY` if authentication is enabled.

```python
import os
from q4engine_client import Q4EngineClient

with Q4EngineClient(
    "http://127.0.0.1:31004",
    api_key=os.environ.get("Q4_API_KEY"),
) as client:
    client.wait_until_ready(timeout=30.0)
    resp = client.chat_completions(
        [{"role": "user", "content": "Hello from Q4Engine!"}],
        max_tokens=128,
        temperature=0.0,
    )
    print(resp.content)
```

For streaming, tool calls and an offline self-test, see the [SDK example](https://github.com/guodongrui-gdr/q4engine/blob/main/examples/q4_sdk_quickstart.py). Report vulnerabilities through the [private reporting channel](https://github.com/guodongrui-gdr/q4engine/security/advisories/new).
