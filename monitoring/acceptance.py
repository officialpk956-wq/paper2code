"""Run from fixture container; only synthetic metrics, local HTTP calls."""
import json, time, urllib.request


def get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.load(response)


def age(value):
    request = urllib.request.Request('http://localhost:8000/age', data=json.dumps({'age': value}).encode(), headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request, timeout=5): pass


def wait_until(check, timeout=180):
    end = time.monotonic()+timeout
    while time.monotonic()<end:
        try:
            if check(): return
        except (OSError, ValueError, KeyError, IndexError): pass
        time.sleep(2)
    raise TimeoutError('Monitoring acceptance condition not reached')


def firing(name):
    return any(a['labels']['alertname']==name and a['state']=='firing' for a in get('http://prometheus:9090/api/v1/alerts')['data']['alerts'])


def delivered(name, status):
    return {'name':name,'status':status} in get('http://localhost:8000/events')

if __name__ == '__main__':
    wait_until(lambda: get('http://prometheus:9090/api/v1/query?query=up')['data']['result'][0]['value'][1]=='1')
    warning='Paper2CodeOutboxDelayed'; critical='Paper2CodeOutboxCritical'
    age(400)
    wait_until(lambda: firing(warning) and delivered(warning,'firing'))
    assert not firing(critical)
    print('WARNING FIRING AND DELIVERY PASS', flush=True)
    age(1000)
    wait_until(lambda: firing(critical) and delivered(critical,'firing'))
    print('CRITICAL FIRING AND DELIVERY PASS', flush=True)
    age(0)
    wait_until(lambda: not firing(warning) and not firing(critical) and delivered(warning,'resolved') and delivered(critical,'resolved'))
    print('RECOVERY AND RESOLVED DELIVERY PASS', flush=True)
