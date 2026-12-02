# Rowwise contraction benchmark: NOT_RUN (#782)

One T4 allocation attempt failed. No GPU assignment was created; CPU/CUDA benchmark and exact oracle checks are NOT_RUN. Thirty expected size/seed/device records explicitly remain NOT_RUN. No numerical comparison, memory estimate, timing ratio or adoption conclusion is fabricated.

Declared source `e909a56265593b2b19e49378b11701f7529c0f58`; committed adapter `ebab3e9f582443267bd6c33e3f7a10ca97c28d47`. Frozen matrices/candidate/warm-up/timing protocol are in bench.py. No library or existing driver edit. No allocation retry loop; retry on the next Engineer run.

Sanitized provider error (URLs and credentials redacted):

```text
╭───────────────────── Traceback (most recent call last) ──────────────────────╮
│ /home/zhangru/.local/share/uv/tools/google-colab-cli/lib/python3.15/site-pac │
│ kages/colab_cli/commands/session.py:141 in new                               │
│                                                                              │
│   138 │                                                                      │
│   139 │   typer.echo(f"[colab] Creating session '{name}'...")                │
│   140 │   try:                                                               │
│ ❱ 141 │   │   res = state.client.assign(                                     │
│   142 │   │   │   uuid.uuid4(), variant=variant, accelerator=accelerator,    │
│       shape=shape                                                            │
│   143 │   │   )                                                              │
│   144 │   except TooManyAssignmentsError:                                    │
│                                                                              │
│ /home/zhangru/.local/share/uv/tools/google-colab-cli/lib/python3.15/site-pac │
│ kages/colab_cli/client.py:285 in assign                                      │
│                                                                              │
│   282 │   │   except ColabRequestError as e:                                 │
│   283 │   │   │   if get_status_code(e) == 412:                              │
│   284 │   │   │   │   raise TooManyAssignmentsError(str(e))                  │
│ ❱ 285 │   │   │   raise e                                                    │
│   286 │   │                                                                  │
│   287 │   │   return res                                                     │
│   288                                                                        │
│                                                                              │
│ /home/zhangru/.local/share/uv/tools/google-colab-cli/lib/python3.15/site-pac │
│ kages/colab_cli/client.py:279 in assign                                      │
│                                                                              │
│   276 │   │   │   return assignment                                          │
│   277 │   │                                                                  │
│   278 │   │   try:                                                           │
│ ❱ 279 │   │   │   res = self._post_assignment(                               │
│   280 │   │   │   │   notebook_hash, assignment.token, variant, accelerator, │
│       shape                                                                  │
│   281 │   │   │   )                                                          │
│   282 │   │   except ColabRequestError as e:                                 │
│                                                                              │
│ /home/zhangru/.local/share/uv/tools/google-colab-cli/lib/python3.15/site-pac │
│ kages/colab_cli/client.py:329 in _post_assignment                            │
│                                                                              │
│   326 │   ) -> PostAssignmentResponse:                                       │
│   327 │   │   url = self._build_assign_url(notebook_hash, variant,           │
│       accelerator, shape)                                                    │
│   328 │   │   headers = {COLAB_XSRF_TOKEN_HEADER["key"]: xsrf_token}         │
│ ❱ 329 │   │   return self._issue_request(                                    │
│   330 │   │   │   url, method="POST", headers=headers,                       │
│       schema=PostAssignmentResponse                                          │
│   331 │   │   )                                                              │
│   332                                                                        │
│                                                                              │
│ /home/zhangru/.local/share/uv/tools/google-colab-cli/lib/python3.15/site-pac │
│ kages/colab_cli/client.py:229 in _issue_request                              │
│                                                                              │
│   226 │   │   self.logger.debug(f"Response Headers: {response.headers}")     │
│   227 │   │   self.logger.debug(f"Response Body: {response.text}")           │
│   228 │   │   if not response.ok:                                            │
│ ❱ 229 │   │   │   raise ColabRequestError(                                   │
│   230 │   │   │   │   f"Failed to issue request {method} {endpoint}:         │
│       {response.reason}",                                                    │
│   231 │   │   │   │   request=response.request,                              │
│   232 │   │   │   │   response=response,                                     │
╰──────────────────────────────────────────────────────────────────────────────╯
ColabRequestError: Failed to issue request POST 
[REDACTED]
bd178ea........&variant=GPU&accelerator=T4: Service Unavailable
```

Controller error: ALLOCATION_FAILED. Explicit stop and authenticated usage readback succeeded:0 assignments,0.00CU/hr,balance292.63CU. No active session remained on the independent sessions readback. Observed GPU/Python/torch/CUDA runtime versions: NOT_RUN. CLI0.7.4 preflight passed.

Task0.00CU; December displayed approximately2.26CU, conservative starting ledger2.40/200CU (hard185), unchanged. Colab runtime released: yes. Deadline2026-12-02 04:20UTC; allocation1200s/science900s/task2CU bounds were not approached.

The #733 final handoff is now present, but #783 adoption still requires the missing same-host CPU/CUDA evidence. Production arithmetic is retained. This is missing evidence, not evidence that the candidate is slower.

Next change to try: retry the same bounded allocation and unchanged benchmark on the next Engineer run; preserve production arithmetic until the specified adoption evidence exists.
