import json
import subprocess
import urllib.request

from launcher import HEALTH_URL, HOST, PORT, selected_checkout


def stop_server():
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=3) as response:
            health = json.load(response)
        if not selected_checkout(health):
            print('No verified selected-model server from this checkout. Nothing stopped.')
            return
        lines = subprocess.check_output(['netstat', '-ano', '-p', 'TCP'], text=True).splitlines()
        for line in lines:
            fields = line.split()
            if (len(fields) == 5 and fields[1] == f'{HOST}:{PORT}' and
                    fields[3] == 'LISTENING' and fields[4] == str(health.get('pid'))):
                subprocess.run(['taskkill', '/PID', fields[4], '/F'], check=True)
                return
        print('Listener ownership not confirmed. Nothing stopped.')
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f'Could not confirm or stop BrainX: {exc}')


if __name__ == '__main__':
    stop_server()