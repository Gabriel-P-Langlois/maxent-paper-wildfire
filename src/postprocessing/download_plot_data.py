"""Download and verify the fire locations and map layers for the paper figures."""
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

root = Path(__file__).resolve().parents[2]


def main():
    archives = {}
    with (root / 'data' / 'manifest.csv').open() as manifest:
        for row in csv.DictReader(manifest):
            if row['root'] != 'MaxEnt' or not row['role'].startswith('plot:'):
                continue
            path = root / row['relative_path']
            url = row['source']
            if path.exists():
                data = path.read_bytes()
            elif url.endswith('.zip'):
                if url not in archives:
                    with urlopen(url, timeout=120) as response:
                        archives[url] = response.read()
                with ZipFile(BytesIO(archives[url])) as archive:
                    data = archive.read(path.name)
            else:
                with urlopen(url, timeout=120) as response:
                    data = response.read()

            if len(data) != int(row['bytes']) or sha256(data).hexdigest() != row['sha256']:
                raise ValueError(f'Check {path} against {url}. Size or SHA-256 mismatch.')
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as output:
                    output.write(data)
            print('Verified', row['relative_path'])


if __name__ == '__main__':
    main()
