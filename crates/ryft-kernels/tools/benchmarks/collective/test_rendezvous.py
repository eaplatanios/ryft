"""Exercise the paired protocol without CUDA or a build."""

import os
import socket
import tempfile
import unittest

from unittest.mock import patch

from rendezvous import FRAME, Phase, exchange

GROUP = b"1" * 32


class RendezvousTests(unittest.TestCase):
    def setUp(self):
        self.local, self.peer = socket.socketpair()
        self.addCleanup(self.local.close)
        self.addCleanup(self.peer.close)
        self.local.settimeout(1)
        self.peer.settimeout(1)

    def test_exchange(self):
        self.peer.sendall(FRAME.pack(GROUP, 2, 1, Phase.DRAINED, 1))
        self.assertEqual(exchange(self.local, GROUP, 0, Phase.DRAINED, 2), (None, True))
        self.assertEqual(self.peer.recv(FRAME.size), FRAME.pack(GROUP, 2, 0, Phase.DRAINED, 0))

    def test_exchange_transfers_owned_descriptor(self):
        with tempfile.TemporaryFile() as source:
            source.write(b"allocation")
            source.seek(0)
            socket.send_fds(self.peer, [FRAME.pack(GROUP, 0, 1, Phase.MAPPING, 0)], [source.fileno()])
            received, cancelled = exchange(self.local, GROUP, 0, Phase.MAPPING, descriptor=source.fileno())

        with os.fdopen(received, "rb") as imported:
            self.assertFalse(cancelled)
            self.assertEqual(imported.read(), b"allocation")

    def test_exchange_rejects_mismatches(self):
        for identity in [(b"2" * 32, 2, 1, Phase.READY), (GROUP, 1, 1, Phase.READY),
                         (GROUP, 2, 0, Phase.READY), (GROUP, 2, 1, Phase.ISSUED)]:
            with self.subTest(identity=identity):
                self.peer.sendall(FRAME.pack(*identity, 0))
                with self.assertRaisesRegex(ValueError, "^mismatched group, generation, rank or phase$"):
                    exchange(self.local, GROUP, 0, Phase.READY, 2)

    def test_exchange_rejects_invalid_cancellation(self):
        for phase, flag in [(Phase.READY, 1), (Phase.DRAINED, 2)]:
            self.peer.sendall(FRAME.pack(GROUP, 1, 1, phase, flag))
            with self.assertRaisesRegex(ValueError, "^unexpected cancellation flag$"):
                exchange(self.local, GROUP, 0, phase, 1)

    def test_exchange_closes_unexpected_descriptor(self):
        with tempfile.TemporaryFile() as source, patch("rendezvous.os.close", wraps=os.close) as close:
            socket.send_fds(self.peer, [FRAME.pack(GROUP, 2, 1, Phase.READY, 0)], [source.fileno()])
            with self.assertRaisesRegex(ValueError, "^invalid allocation descriptor count$"):
                exchange(self.local, GROUP, 0, Phase.READY, 2)
            close.assert_called_once()
            self.assertNotEqual(close.call_args.args[0], source.fileno())

    def test_exchange_rejects_missing_descriptor(self):
        self.peer.sendall(FRAME.pack(GROUP, 0, 1, Phase.MAPPING, 0))
        with self.assertRaisesRegex(ValueError, "^invalid allocation descriptor count$"):
            exchange(self.local, GROUP, 0, Phase.MAPPING)

    def test_exchange_lost_peer(self):
        self.peer.sendall(b"partial")
        self.peer.shutdown(socket.SHUT_WR)
        with self.assertRaisesRegex(ConnectionError, "^peer disconnected during rendezvous$"):
            exchange(self.local, GROUP, 0, Phase.DRAINED, 1)

    def test_exchange_stalled_peer(self):
        self.local.settimeout(0.05)
        with self.assertRaises(TimeoutError):
            exchange(self.local, GROUP, 0, Phase.JOIN)


if __name__ == "__main__":
    unittest.main()
