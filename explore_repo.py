import requests
headers = {'Accept': 'application/vnd.github.v3+json'}

urls_to_try = [
    'https://api.github.com/repos/chinese-poetry/chinese-poetry/contents/',
    'https://api.github.com/repos/chinese-poetry/chinese-poetry/contents/json',
    'https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/main/json/poet.tang.0.json',
    'https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/refs/heads/master/json/poet.tang.0.json',
]

for url in urls_to_try:
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        print(f'{resp.status_code} - {url} ({len(resp.content):,} bytes)')
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list):
                names = [d.get('name', '?') for d in data[:15]]
                print(f'  -> {len(data)} entries: {names}')
            elif isinstance(data, dict):
                print(f'  -> Keys: {list(data.keys())[:5]}')
    except Exception as e:
        print(f'  ERROR: {e}')
