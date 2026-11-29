#!/usr/bin/env python3
"""Start, stop and check Beam on four DGX Sparks over SSH. Python 3.10+, stdlib only.

  python3 scripts/spark_beam.py preflight --profile configs/beam-tp4-winner.json
  python3 scripts/spark_beam.py start     --profile configs/beam-tp4-winner.json
  python3 scripts/spark_beam.py status
  python3 scripts/spark_beam.py stop

Reads configs/cluster.env (copy configs/cluster.env.example). Runs commands on
each Spark with plain `ssh <alias>`, so key-based SSH and passwordless docker
must already work. `start --drop-caches` also needs passwordless sudo.

Provenance: the docker arguments, environment and start order are the ones our
own launcher used for every measured run (Nov 12-28, 2026). This file is a
clean rewrite of that launcher for other clusters; the rewrite itself has not
been run against our cluster. Read it before running it.
"""
import argparse, json, os, shlex, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = 'spark-beam'


def load_env(path):
    env = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            env[k.strip()] = v.strip().strip('"')
    for k in ('SPARK_HOSTS', 'SPARK_FABRIC_IPS', 'SPARK1_LAN_IP', 'HF_HUB', 'BEAM_CACHE_DIR'):
        if not env.get(k) or '<' in env[k]:
            sys.exit(f'{path}: set {k}')
    env['hosts'] = env['SPARK_HOSTS'].split()
    env['ips'] = env['SPARK_FABRIC_IPS'].split()
    if len(env['hosts']) != 4 or len(env['ips']) != 4:
        sys.exit('This recipe is TP4: exactly four hosts and four fabric IPs')
    return env


def ssh(host, cmd, check=True, timeout=120):
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', host, cmd], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError(f'{host}: {cmd}\n{r.stdout}{r.stderr}')
    return r.stdout.strip()


def expand(s, env):
    for k, v in env.items():
        if isinstance(v, str):
            s = s.replace('${' + k + '}', v)
    return s


def api(env, path, timeout=5):
    url = f"http://{env['SPARK1_LAN_IP']}:{env.get('API_PORT', '8000')}{path}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode()


def preflight(env, prof):
    ok = True
    ckpt = f"{env['HF_HUB']}/models--{prof['model']['repo'].replace('/', '--')}/snapshots/{prof['model']['revision']}"
    drafter = f"{env['HF_HUB']}/models--{prof['drafter']['repo'].replace('/', '--')}/snapshots/{prof['drafter']['revision']}"
    for h in env['hosts']:
        checks = {
            'no running containers': ssh(h, 'docker ps -q', check=False) == '',
            'GPU idle': ssh(h, 'nvidia-smi --query-compute-apps=pid --format=csv,noheader', check=False) == '',
            'image present': ssh(h, f"docker image inspect {shlex.quote(prof['image'])} >/dev/null 2>&1 && echo y", check=False) == 'y',
            'checkpoint present': ssh(h, f'test -f {shlex.quote(ckpt)}/config.json && echo y', check=False) == 'y',
            'drafter present': ssh(h, f'test -f {shlex.quote(drafter)}/config.json && echo y', check=False) == 'y',
            f'no stale {NAME} container': NAME not in ssh(h, "docker ps -a --format '{{.Names}}'", check=False).split(),
        }
        if 'BEAM_FP8_ATTENTION_PATH' in prof['environment']:
            checks['FP8 overlay present'] = ssh(h, f"test -f {shlex.quote(env.get('BEAM_FP8_ATTENTION_DIR', '/nonexistent'))}/attention.safetensors && echo y", check=False) == 'y'
        df = ssh(h, f"df -BG --output=avail,pcent {shlex.quote(env['HF_HUB'])} | tail -1", check=False).split()
        if len(df) == 2:
            free, pct = int(df[0].rstrip('G')), int(df[1].rstrip('%'))
            checks[f'disk ok ({free} GB free, {pct}% used)'] = free >= 60 and pct < 90
        for k, v in checks.items():
            print(f"{h:12s} {'OK  ' if v else 'FAIL'} {k}")
            ok &= v
    try:
        api(env, '/health', timeout=2)
        print('FAIL another API is already answering on the head port'); ok = False
    except Exception:
        print('OK   API port free')
    return ok


def start(env, prof, drop_caches, timeout):
    if not preflight(env, prof):
        sys.exit('Preflight failed. Fix the FAIL lines first (stop other models, free disk, finish copies).')
    if drop_caches:
        # GB10 shares host RAM with the GPU. Page cache left by large file copies can make
        # vLLM's startup memory check fail, so we released it before every start.
        for h in env['hosts']:
            ssh(h, "sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null")
    ckpt_root = f"{env['HF_HUB']}/models--{prof['model']['repo'].replace('/', '--')}"
    for rank, h in enumerate(env['hosts']):
        ssh(h, f"mkdir -p {shlex.quote(env['BEAM_CACHE_DIR'])}")
        cmd = ['docker', 'create', '--pull=never', '--platform', 'linux/arm64', '--name', NAME, '--restart=no',
               '--gpus', 'all', '--network', 'host', '--ipc', 'host', '--device', '/dev/infiniband',
               '--ulimit', 'memlock=-1', '--memory', '112g', '--memory-swap', '112g', '--oom-score-adj', '500',
               '--mount', f'type=bind,src={ckpt_root},dst=/beam-checkpoint,readonly',
               '--mount', f"type=bind,src={env['BEAM_CACHE_DIR']},dst=/root/.cache",
               '--entrypoint', 'vllm']
        for m in prof.get('extra_mounts', []):
            cmd += ['--mount', f"type=bind,src={expand(m['source'], env)},dst={m['destination']},readonly"]
        for k, v in dict(prof['environment'], VLLM_HOST_IP=env['ips'][rank]).items():
            cmd += ['-e', f'{k}={v}']
        cmd += [prof['image']] + prof['serve_args'] + ['--node-rank', str(rank), '--master-addr', env['ips'][0],
                                                       '--master-port', str(prof['master_port'])]
        if rank:
            cmd += ['--headless']
        ssh(h, shlex.join(cmd))
        print('created', h, 'rank', rank)
    for h in reversed(env['hosts']):  # workers first, head last
        ssh(h, f'docker start {NAME}')
        print('started', h)
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if api(env, '/health')[0] == 200:
                break
        except Exception:
            pass
        for h in env['hosts']:
            state = ssh(h, f"docker inspect {NAME} --format '{{{{.State.Status}}}}'", check=False)
            if state != 'running':
                print(ssh(h, f'docker logs --tail 80 {NAME} 2>&1', check=False))
                sys.exit(f'{h}: container {state}; stopped waiting. Run `stop` before retrying.')
        time.sleep(15)
    else:
        sys.exit('Timed out waiting for /health')
    models = json.loads(api(env, '/v1/models', timeout=10)[1])
    print('models:', [(m['id'], m.get('max_model_len')) for m in models['data']])
    if 'BEAM_FP8_ATTENTION_PATH' in prof['environment']:
        for h in env['hosts']:
            logs = ssh(h, f'docker logs {NAME} 2>&1 | grep -c BEAM_FP8_ATTENTION_REPLAY_VERIFIED', check=False)
            print(h, 'FP8 attention replay verified' if logs not in ('', '0') else 'FP8 replay marker not seen yet (it appears after the first single-user decode)')
    print('READY')


def stop(env):
    for h in env['hosts']:
        ssh(h, f'docker stop -t 30 {NAME} >/dev/null 2>&1; docker rm {NAME} >/dev/null 2>&1; true')
        busy = ssh(h, 'nvidia-smi --query-compute-apps=pid --format=csv,noheader', check=False)
        print(h, 'stopped, GPU idle' if not busy else f'stopped, but GPU still busy: {busy}')


def status(env):
    for h in env['hosts']:
        print(h, ssh(h, f"docker ps -a --filter name=^{NAME}$ --format '{{{{.Status}}}}'", check=False) or 'no container',
              '|', ssh(h, "df -h --output=avail,pcent / | tail -1", check=False))
    try:
        print('health', api(env, '/health')[0])
    except Exception as e:
        print('health: not answering', type(e).__name__)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=['preflight', 'start', 'stop', 'status'])
    p.add_argument('--profile', default=str(ROOT / 'configs/beam-tp4-winner.json'))
    p.add_argument('--cluster', default=str(ROOT / 'configs/cluster.env'))
    p.add_argument('--drop-caches', action='store_true', help='release Linux page cache on all four before starting (needs sudo -n)')
    p.add_argument('--timeout', type=int, default=3600, help='seconds to wait for /health (first boot compiles and autotunes)')
    a = p.parse_args()
    env = load_env(a.cluster)
    prof = json.loads(Path(a.profile).read_text())
    if a.action == 'preflight':
        sys.exit(0 if preflight(env, prof) else 1)
    {'start': lambda: start(env, prof, a.drop_caches, a.timeout), 'stop': lambda: stop(env), 'status': lambda: status(env)}[a.action]()


if __name__ == '__main__':
    main()
