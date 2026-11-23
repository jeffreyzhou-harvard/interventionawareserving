"""Forward extra local TCP ports to one vLLM port (job.sh PORTS_PER_RUN > 1).

MAC starts one inference thread per configured port (threads are keyed by port), so a run sends one
request at a time unless its config lists several ports. The authors' deploy scripts forward 20-32 ports
to each vLLM instance (utils/scripts/run_vllm-1.sh); this does the same on one machine, byte for byte.

Usage: port_fanout.py TARGET_PORT PORT[,PORT...]
"""
import asyncio
import sys


async def pipe(r, w):
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        w.close()


async def main(target, ports):
    async def handle(cr, cw):
        try:
            sr, sw = await asyncio.open_connection("127.0.0.1", target)
        except OSError:
            cw.close()
            return
        await asyncio.gather(pipe(cr, sw), pipe(sr, cw))

    servers = [await asyncio.start_server(handle, "127.0.0.1", p) for p in ports]
    print(f"forwarding {ports} -> {target}", flush=True)
    await asyncio.gather(*(s.serve_forever() for s in servers))


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]), [int(p) for p in sys.argv[2].split(",")]))
