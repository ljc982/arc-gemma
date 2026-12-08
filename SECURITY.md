# Security

arc-gemma runs a local model and a local HTTP server.  It does not send prompts
or weights anywhere.

- The dashboard and API bind to `127.0.0.1` by default.  Do not expose the port
  to the internet without an authenticating reverse proxy.
- The proxy forwards `Authorization` and `x-api-key` headers to the local
  engine only.
- Model files and the MTP drafter are loaded from local paths.  The repository
  does not download models.
- `arc pack` executes `llama-quantize` with a generated argument list; paths are
  passed as separate argv entries, not through a shell.
- The engine runs with the privileges of the current user.  Treat model files
  as untrusted input: a malicious GGUF can trigger bugs in the GGUF reader or
  the engine.  Run in a container/VM if you are evaluating unknown weights.

To report a vulnerability, open a private security advisory on GitHub rather
than a public issue.
