"""gRPC 服务启动入口。"""
from __future__ import annotations

import argparse
import logging
import signal
from concurrent import futures

import grpc

from .blueprint import load_blueprint
from .generated import poker_helper_pb2_grpc as pb_grpc
from .service import PokerHelperService


def main() -> None:
    parser = argparse.ArgumentParser(description="Texas Hold'em gRPC helper server")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--blueprint",
        type=str,
        default=None,
        help="path to blueprint .npz; omit = UniformBlueprint stub",
    )
    parser.add_argument(
        "--min-visits",
        type=int,
        default=5,
        help="visit-gated fallback 阈值；< 此值的 infoset 退化为 uniform；0 关闭",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )
    log = logging.getLogger("poker_helper.server")

    blueprint = load_blueprint(args.blueprint, min_visits=args.min_visits)
    log.info(
        "blueprint loaded: %s  (min_visits=%d)",
        blueprint.version, args.min_visits,
    )

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=args.workers))
    pb_grpc.add_PokerHelperServicer_to_server(PokerHelperService(blueprint), server)
    server.add_insecure_port(f"[::]:{args.port}")
    server.start()
    log.info("listening on :%d (workers=%d)", args.port, args.workers)

    stop_event = futures.Future()

    def _shutdown(signum, _frame):
        log.info("signal %d received, shutting down", signum)
        if not stop_event.done():
            stop_event.set_result(None)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    stop_event.result()
    server.stop(grace=5).wait()
    log.info("server stopped")


if __name__ == "__main__":
    main()
