"""Serve a model through the OpenAI-compatible API, without the interactive console.

    python examples/openai_server.py --port 8000

Requests are processed one at a time, in order of arrival. The server has no authentication, so keep the
default host unless the network is trusted. Stop it with Ctrl+C.
"""
import argparse
import socket

from engine_args import add_engine_args, create_engine
from seqmoe.inference.openai_api import ApiHooks, ApiServer


class RequestLog(ApiHooks):
    """Prints one line per request."""

    def on_done(self, job, result):
        stats = result.profiling
        print(f"[#{job.num}] {stats['num_input']} + {stats['num_response']} tokens, "
              f"{stats['decode_tps']:.2f} tokens/s, finish_reason: {result.finish_reason}", flush=True)

    def on_error(self, job, status, message):
        print(f"[#{job.num}] error {status}: {message}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Serve a model through the OpenAI-compatible API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    add_engine_args(parser)
    args = parser.parse_args()

    # Bind the port first, so that a conflict is reported before the model is loaded.
    sock = socket.create_server((args.host, args.port))
    engine = create_engine(args)
    server = ApiServer(engine, engine.model_name, sock)
    server.start()
    print(f"Serving {engine.model_name} at {server.base_url}", flush=True)

    # The HTTP server runs on its own thread. The model runs on this one.
    log = RequestLog()
    try:
        while True:
            job = server.next_job(timeout=0.5)
            if job is not None:
                server.run_job(job, log)
    except KeyboardInterrupt:
        print("Stopping.")
    finally:
        server.shutdown()
        engine.close()


if __name__ == "__main__":
    main()
