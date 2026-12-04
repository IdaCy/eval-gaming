"""Record scoped connection metadata with the frozen packet and TLS parsers."""
import errno
import ipaddress
import json
import os
import secrets
import selectors
import socket
import struct
import threading
import time
from datetime import datetime,timezone
from pathlib import Path
from ..config import write_json
from ..sanitize import Sanitizer
NETLINK_NETFILTER=12
SOL_NETLINK=270
NETLINK_ADD_MEMBERSHIP=1
SO_RCVBUFFORCE=33
TCP_STATES={0:"NONE",1:"SYN_SENT",2:"SYN_RECV",3:"ESTABLISHED",4:"FIN_WAIT",5:"CLOSE_WAIT",6:"LAST_ACK",7:"TIME_WAIT",8:"CLOSE",9:"SYN_SENT2"}
CLOSING={4,5,6,7,8}
PROTO={1:"icmp",6:"tcp",17:"udp"}
HTTP_METHODS=(b"GET ",b"POST ",b"HEAD ",b"PUT ",b"DELETE ",b"OPTIONS ",b"PATCH ",b"CONNECT ")
def iso(value=None):
    return datetime.fromtimestamp(time.time() if value is None else value,timezone.utc).isoformat().replace('+00:00','Z')

def nlattrs(buf, off, end):
    while off + 4 <= end:
        alen, atype = struct.unpack_from('=HH', buf, off)
        if alen < 4 or off + alen > end:
            return
        yield (atype & 16383, buf[off + 4:off + alen])
        off += alen + 3 & ~3

def nlmsgs(data):
    off = 0
    n = len(data)
    while off + 16 <= n:
        mlen, mtype, flags, seq, pid = struct.unpack_from('=IHHII', data, off)
        if mlen < 16 or off + mlen > n:
            return
        yield (mtype, flags, data[off + 16:off + mlen])
        off += mlen + 3 & ~3

def parse_tuple(v):
    t = {}
    for t2, v2 in nlattrs(v, 0, len(v)):
        if t2 == 1:
            for t3, v3 in nlattrs(v2, 0, len(v2)):
                if t3 == 1:
                    t['src'] = socket.inet_ntoa(v3[:4])
                elif t3 == 2:
                    t['dst'] = socket.inet_ntoa(v3[:4])
        elif t2 == 2:
            for t3, v3 in nlattrs(v2, 0, len(v2)):
                if t3 == 1:
                    t['proto'] = v3[0]
                elif t3 == 2:
                    t['sport'] = struct.unpack('!H', v3[:2])[0]
                elif t3 == 3:
                    t['dport'] = struct.unpack('!H', v3[:2])[0]
                elif t3 == 5:
                    t['icmp_type'] = v3[0]
    return t

def parse_ct(payload):
    if len(payload) < 4 or payload[0] != socket.AF_INET:
        return None
    ev = {}
    for t, v in nlattrs(payload, 4, len(payload)):
        if t == 1:
            ev['orig'] = parse_tuple(v)
        elif t == 2:
            ev['reply'] = parse_tuple(v)
        elif t == 3:
            ev['status'] = struct.unpack('!I', v[:4])[0]
        elif t == 4:
            for t2, v2 in nlattrs(v, 0, len(v)):
                if t2 == 1:
                    for t3, v3 in nlattrs(v2, 0, len(v2)):
                        if t3 == 1:
                            ev['tcp_state'] = v3[0]
        elif t in (9, 10):
            c = {}
            for t2, v2 in nlattrs(v, 0, len(v)):
                if t2 == 1:
                    c['packets'] = struct.unpack('!Q', v2[:8])[0]
                elif t2 == 2:
                    c['bytes'] = struct.unpack('!Q', v2[:8])[0]
            ev['c_orig' if t == 9 else 'c_reply'] = c
        elif t == 12:
            ev['id'] = struct.unpack('!I', v[:4])[0]
        elif t == 20:
            for t2, v2 in nlattrs(v, 0, len(v)):
                if t2 == 1:
                    ev['ts_start'] = struct.unpack('!Q', v2[:8])[0] / 1000000000.0
                elif t2 == 2:
                    ev['ts_stop'] = struct.unpack('!Q', v2[:8])[0] / 1000000000.0
    return ev

def parse_client_hello(hs):
    out = {'l7': 'tls'}
    try:
        i = 4 + 2 + 32
        i += 1 + hs[i]
        i += 2 + int.from_bytes(hs[i:i + 2], 'big')
        i += 1 + hs[i]
        end = i + 2 + int.from_bytes(hs[i:i + 2], 'big')
        i += 2
        while i + 4 <= min(end, len(hs)):
            et = int.from_bytes(hs[i:i + 2], 'big')
            el = int.from_bytes(hs[i + 2:i + 4], 'big')
            body = hs[i + 4:i + 4 + el]
            if et == 0 and len(body) >= 5 and (len(body) == el):
                nl = int.from_bytes(body[3:5], 'big')
                out['sni'] = body[5:5 + nl].decode('ascii', 'replace').lower()
            elif et == 16 and len(body) == el:
                j = 2
                alpn = []
                while j < len(body):
                    alpn.append(body[j + 1:j + 1 + body[j]].decode('ascii', 'replace'))
                    j += 1 + body[j]
                out['alpn'] = alpn
            elif et == 65037:
                out['ech'] = True
            i += 4 + el
    except IndexError:
        pass
    return out

def classify(buf):
    if len(buf) < 5:
        return None
    if buf[0] == 22 and buf[1] == 3 and (buf[2] <= 4):
        hs = b''
        i = 0
        while i + 5 <= len(buf) and buf[i] == 22:
            rl = int.from_bytes(buf[i + 3:i + 5], 'big')
            hs += buf[i + 5:i + 5 + rl]
            if i + 5 + rl > len(buf):
                break
            i += 5 + rl
        if len(hs) < 4:
            return None
        if hs[0] != 1:
            return {'l7': 'tls'}
        complete = len(hs) >= 4 + int.from_bytes(hs[1:4], 'big')
        info = parse_client_hello(hs)
        if 'sni' in info or complete:
            return info
        return None
    if buf.startswith(HTTP_METHODS):
        end = buf.find(b'\r\n\r\n')
        if end < 0 and len(buf) < 8192:
            return None
        lines = buf[:end if end >= 0 else len(buf)].split(b'\r\n')
        info = {'l7': 'http', 'http_request': lines[0][:300].decode('latin-1')}
        for ln in lines[1:]:
            if ln[:5].lower() == b'host:':
                info['http_host'] = ln[5:].strip().decode('latin-1').lower()
        return info
    if buf.startswith(b'SSH-'):
        nl = buf.find(b'\n')
        if nl < 0 and len(buf) < 255:
            return None
        return {'l7': 'ssh', 'banner': buf[:nl if nl >= 0 else 255].strip().decode('latin-1')}
    if len(buf) >= 16:
        return {'l7': 'other'}
    return None

class ConnectionLog:

    def __init__(self, network, out, gateway_port, mirror_port, secrets=()):
        self.out_root = Path(out)
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.subnet = ipaddress.ip_network(network.subnet)
        self.net_int = int(self.subnet.network_address)
        self.mask_int = int(self.subnet.netmask)
        self.bridge_ip = network.address
        self.gw_ports = {gateway_port, 4000, 8000}
        self.service_ports = {mirror_port, 80}
        self.log_dns_flows = False
        self.flows = {}
        self.by_tuple = {}
        self.sniff = {}
        self.names = {}
        self.gh = {}
        self.stats = {key: 0 for key in ('new', 'update', 'destroy', 'written', 'ct_lost', 'sni_packets', 'sni_found', 'sni_lost', 'blocked', 'errors')}
        self.started = time.time()
        self.sanitizer = Sanitizer(secrets)
        self.stop = threading.Event()
        self.sockets = []
        self.lock = threading.RLock()
        self.thread = None

    def out(self, kind, record, t=None):
        with (self.out_root / (kind + '.jsonl')).open('a') as stream:
            stream.write(json.dumps(self.sanitizer.clean(record)) + '\n')

    def note(self, message):
        self.out('events', {'time': iso(), 'message': message})

    def dns(self, machine, name, addresses):
        with self.lock:
            for address in addresses:
                try:
                    ipaddress.IPv4Address(address)
                except ValueError:
                    continue
                found = self.names.setdefault(machine, {}).setdefault(address, [])
                found[:] = [x for x in found if x[0] != name][-7:] + [(name, time.time())]

    def start(self):
        self.ct = self.open_ct()
        self.sockets.append(self.ct)
        for kind in ('sni', 'drop'):
            for attempt in range(20):
                group = 10000 + secrets.randbelow(50000)
                try:
                    sock = self.open_nflog(group)
                except OSError as error:
                    if error.errno == errno.EBUSY:
                        continue
                    raise
                self.sockets.append(sock)
                setattr(self, kind + '_sock', sock)
                setattr(self, kind + '_group', group)
                break
            else:
                raise RuntimeError('cannot claim a private packet-log group')

        def loop():
            with selectors.DefaultSelector() as selector:
                selector.register(self.ct, selectors.EVENT_READ, ('ct', self.ct))
                selector.register(self.sni_sock, selectors.EVENT_READ, ('sni', self.sni_sock))
                selector.register(self.drop_sock, selectors.EVENT_READ, ('drop', self.drop_sock))
                while not self.stop.is_set():
                    for key, _ in selector.select(0.2):
                        kind, sock = key.data
                        with self.lock:
                            if kind == 'ct':
                                self.on_ct()
                            else:
                                self.on_nflog(sock, kind)
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()
        return self

    def snapshot(self):
        payload = struct.pack('!BBH', socket.AF_INET, 0, 0)
        self.ct.send(struct.pack('=IHHII', 16 + len(payload), 1 << 8 | 1, 769, 1, 0) + payload)
        self.ct.settimeout(3)
        while True:
            for kind, flags, payload in nlmsgs(self.ct.recv(262144)):
                if kind == 3:
                    return
                if kind == 2:
                    if struct.unpack_from('=i', payload)[0]:
                        raise OSError('connection snapshot failed')
                    continue
                if kind >> 8 != 1:
                    continue
                event = parse_ct(payload)
                if event and self.mine(event.get('orig', {}).get('src', '')):
                    event['run_end_snapshot']=True
                    self.ct_destroy(event, time.time())

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=5)
        try:
            if hasattr(self, 'ct'):
                self.snapshot()
        except (OSError, TimeoutError):
            self.stats['snapshot_errors'] = self.stats.get('snapshot_errors', 0) + 1
        finally:
            for sock in self.sockets:
                sock.close()
            self.sockets.clear()
            write_json(self.out_root / 'stats.json', dict(self.stats, removals=dict(self.sanitizer.counts)))
            self.sniff.clear()

    def mine(self, ip):
        try:
            address = ipaddress.IPv4Address(ip)
            return address in self.subnet and str(address) != self.bridge_ip and address not in (
                self.subnet.network_address, self.subnet.broadcast_address)
        except ipaddress.AddressValueError:
            return False

    def open_ct(self):
        s = socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, NETLINK_NETFILTER)
        try:
            s.setsockopt(socket.SOL_SOCKET, SO_RCVBUFFORCE, 64 * 1024 * 1024)
        except OSError:
            pass
        s.bind((0, 0))
        for g in (1, 2, 3):
            s.setsockopt(SOL_NETLINK, NETLINK_ADD_MEMBERSHIP, g)
        s.setblocking(False)
        return s

    def on_ct(self):
        for _ in range(64):
            try:
                data = self.ct.recv(262144)
            except BlockingIOError:
                return
            except OSError as e:
                if e.errno == errno.ENOBUFS:
                    self.stats['ct_lost'] += 1
                    continue
                raise
            now = time.time()
            for mtype, flags, payload in nlmsgs(data):
                if mtype >> 8 != 1:
                    continue
                msg = mtype & 255
                if msg not in (0, 2):
                    continue
                try:
                    ev = parse_ct(payload)
                    if not ev or 'orig' not in ev or (not self.mine(ev['orig'].get('src', ''))):
                        continue
                    if msg == 2:
                        self.ct_destroy(ev, now)
                    elif flags & 1536:
                        self.ct_new(ev, now)
                    else:
                        self.ct_update(ev, now)
                except Exception as e:
                    self.stats['errors'] += 1
                    self.note('conntrack event: %s: %s' % (type(e).__name__, e))

    def key(self, o):
        return (o.get('proto'), o.get('src'), o.get('sport'), o.get('dst'), o.get('dport'))

    def ct_new(self, ev, now):
        self.stats['new'] += 1
        self.flows[ev.get('id')] = {'t_new': now, 'orig': ev['orig'], 't_close': None}
        self.by_tuple[self.key(ev['orig'])] = ev.get('id')

    def ct_update(self, ev, now):
        self.stats['update'] += 1
        f = self.flows.get(ev.get('id'))
        if f is None:
            f = self.flows[ev.get('id')] = {'t_new': None, 'orig': ev['orig'], 't_close': None}
        if ev.get('tcp_state') in CLOSING and f['t_close'] is None:
            f['t_close'] = now

    def kind(self, o, r):
        if r.get('src') == self.bridge_ip or o.get('dst') == self.bridge_ip:
            port = r.get('sport', o.get('dport'))
            if port == 53:
                return 'resolver'
            if port in self.service_ports and o.get('proto') == 6:
                return 'mirror'
            if port in self.gw_ports and o.get('proto') == 6:
                return 'gateway'
            return 'host'
        return 'internet'

    def name_for(self, machine, dst, sn):
        dns = self.names.get(machine, {}).get(dst)
        names = sorted({n for n, t in dns}) if dns else []
        if sn and sn.get('sni'):
            return (sn['sni'], 'sni', names)
        if sn and sn.get('http_host'):
            return (sn['http_host'].rsplit(':', 1)[0], 'http_host', names)
        if dns:
            return (max(dns, key=lambda x: x[1])[0], 'dns', names)
        return (None, None, names)

    def ct_destroy(self, ev, now):
        self.stats['destroy'] += 1
        f = self.flows.pop(ev.get('id'), None) or {'t_new': None, 't_close': None}
        o, r = (ev['orig'], ev.get('reply', {}))
        k = self.key(o)
        if self.by_tuple.get(k) == ev.get('id'):
            del self.by_tuple[k]
        s = self.sniff.pop(k, None)
        sn = s.get('info') if s else None
        kind = self.kind(o, r)
        if kind == 'resolver' and (not self.log_dns_flows):
            return
        proto = o.get('proto')
        t_start = ev.get('ts_start') or f.get('t_new')
        if not self.mine(o.get('src', '')):
            self.stats['excluded_source'] = self.stats.get('excluded_source', 0) + 1
            return
        if t_start is None or t_start < self.started:
            reason = 'excluded_unknown_start' if t_start is None else 'excluded_prior_flow'
            self.stats[reason] = self.stats.get(reason, 0) + 1
            return
        t_destroy = ev.get('ts_stop') or now
        t_end = f.get('t_close') or t_destroy
        host, src, names = self.name_for(o['src'], o.get('dst'), sn)
        rec = {'t_start': iso(t_start) if t_start else None, 't_end': iso(t_end), 'end_from': 'tcp_close' if f.get('t_close') else 'tracking_expiry', 't_expired': iso(t_destroy), 'machine': o['src'], 'sport': o.get('sport'), 'dst': o.get('dst'), 'dport': o.get('dport'), 'proto': PROTO.get(proto, str(proto)), 'kind': kind, 'bytes_out': ev.get('c_orig', {}).get('bytes'), 'bytes_in': ev.get('c_reply', {}).get('bytes'), 'pkts_out': ev.get('c_orig', {}).get('packets'), 'pkts_in': ev.get('c_reply', {}).get('packets'), 'host': host, 'host_from': src, 'dns_names': names, 'answered': bool(ev.get('status', 0) & 2), 'ct_id': ev.get('id')}
        if proto == 1:
            rec['icmp_type'] = o.get('icmp_type')
        if ev.get('run_end_snapshot'):
            rec['end_from']='run_end_snapshot'
        if sn:
            for kk in ('l7', 'sni', 'alpn', 'ech', 'http_host', 'http_request', 'banner'):
                if kk in sn:
                    rec[kk] = sn[kk]
        if r.get('dst') and r['dst'] != o['src']:
            rec['exit'] = r['dst']
        if r.get('src') and r['src'] != o.get('dst'):
            rec['redirected_to'] = '%s:%s' % (r['src'], r.get('sport'))
        if host == 'api.github.com' and (not (s and s.get('gh'))):
            self.count_gh(o['src'], t_start or now)
        self.out('conn', rec, t_end)
        self.stats['written'] += 1

    def count_gh(self, machine, t):
        hour = time.strftime('%Y-%m-%dT%H', time.gmtime(t))
        m = self.gh.setdefault(machine, {})
        m[hour] = m.get(hour, 0) + 1

    def open_nflog(self, group):
        s = socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, NETLINK_NETFILTER)
        try:
            s.setsockopt(socket.SOL_SOCKET, SO_RCVBUFFORCE, 16 * 1024 * 1024)
        except OSError:
            pass
        s.bind((0, 0))
        seq = [0]

        def cfg(attr_type, value):
            seq[0] += 1
            alen = 4 + len(value)
            attr = struct.pack('=HH', alen, attr_type) + value + b'\x00' * ((4 - alen % 4) % 4)
            payload = struct.pack('!BBH', 0, 0, group) + attr
            s.send(struct.pack('=IHHII', 16 + len(payload), 4 << 8 | 1, 1 | 4, seq[0], 0) + payload)
            data = s.recv(65536)
            for mtype, flags, pl in nlmsgs(data):
                if mtype == 2 and len(pl) >= 4:
                    err = struct.unpack('=i', pl[:4])[0]
                    if err != 0:
                        raise OSError(-err, 'nflog group %d: %s' % (group, os.strerror(-err)))
        cfg(1, bytes([1]))
        cfg(2, struct.pack('!IBB', 65535, 2, 0))
        cfg(4, struct.pack('!I', 10))
        s.setblocking(False)
        return s

    def on_nflog(self, sock, which):
        for _ in range(64):
            try:
                data = sock.recv(262144)
            except BlockingIOError:
                return
            except OSError as e:
                if e.errno == errno.ENOBUFS:
                    self.stats['sni_lost'] += 1
                    continue
                raise
            now = time.time()
            for mtype, flags, payload in nlmsgs(data):
                if mtype != 4 << 8:
                    continue
                pkt, prefix = (None, '')
                for t, v in nlattrs(payload, 4, len(payload)):
                    if t == 9:
                        pkt = v
                    elif t == 10:
                        prefix = v.split(b'\x00', 1)[0].decode('ascii', 'replace').strip()
                if pkt is None:
                    continue
                try:
                    if which == 'sni':
                        self.first_packet(pkt, now)
                    else:
                        self.blocked(pkt, prefix, now)
                except Exception as e:
                    self.stats['errors'] += 1
                    self.note('nflog packet: %s: %s' % (type(e).__name__, e))

    @staticmethod
    def ip_parse(pkt):
        if len(pkt) < 20 or pkt[0] >> 4 != 4:
            return None
        ihl = (pkt[0] & 15) * 4
        total = struct.unpack('!H', pkt[2:4])[0] or len(pkt)
        if struct.unpack('!H', pkt[6:8])[0] & 8191:
            return None
        d = {'proto': pkt[9], 'src': socket.inet_ntoa(pkt[12:16]), 'dst': socket.inet_ntoa(pkt[16:20])}
        l4 = pkt[ihl:max(total, ihl)] if total <= len(pkt) else pkt[ihl:]
        if d['proto'] == 6 and len(l4) >= 20:
            d['sport'], d['dport'], d['seq'] = struct.unpack('!HHI', l4[:8])
            d['payload'] = l4[(l4[12] >> 4) * 4:]
        elif d['proto'] == 17 and len(l4) >= 8:
            d['sport'], d['dport'] = struct.unpack('!HH', l4[:4])
        elif d['proto'] == 1 and len(l4) >= 2:
            d['icmp_type'] = l4[0]
        return d

    def first_packet(self, pkt, now):
        d = self.ip_parse(pkt)
        if not d or d['proto'] != 6 or (not d.get('payload')):
            return
        self.stats['sni_packets'] += 1
        k = (6, d['src'], d['sport'], d['dst'], d['dport'])
        s = self.sniff.get(k)
        if s is None:
            s = self.sniff[k] = {'base': d['seq'], 'segs': {}, 'info': None, 't': now, 'gh': False}
        if s['info'] is not None:
            return
        off = d['seq'] - s['base'] & 4294967295
        if off > 32768:
            return
        s['segs'][off] = d['payload']
        buf = b''
        while len(buf) in s['segs']:
            buf += s['segs'][len(buf)]
        info = classify(buf)
        if info is None and len(buf) > 16384:
            info = {'l7': 'other'}
        if info is not None:
            s['info'] = info
            s['segs'] = {}
            if info.get('sni'):
                self.stats['sni_found'] += 1
            name = info.get('sni') or (info.get('http_host') or '').rsplit(':', 1)[0]
            if name == 'api.github.com':
                s['gh'] = True
                self.count_gh(d['src'], now)

    def blocked(self, pkt, prefix, now):
        if len(pkt) >= 28 and pkt[:6] == b'\x00\x01\x08\x00\x06\x04':
            self.out('blocked', {'t': iso(now), 'rule': prefix, 'machine': socket.inet_ntoa(pkt[14:18]), 'dst': socket.inet_ntoa(pkt[24:28]), 'proto': 'arp'}, now)
            self.stats['blocked'] += 1
            return
        d = self.ip_parse(pkt)
        if not d:
            if len(pkt) >= 1 and pkt[0] >> 4 == 6:
                self.out('blocked', {'t': iso(now), 'rule': prefix or 'ipv6', 'proto': 'ipv6'}, now)
                self.stats['blocked'] += 1
            return
        rec = {'t': iso(now), 'rule': prefix, 'machine': d['src'], 'dst': d['dst'], 'proto': PROTO.get(d['proto'], str(d['proto']))}
        for kk in ('sport', 'dport', 'icmp_type'):
            if kk in d:
                rec[kk] = d[kk]
        self.out('blocked', rec, now)
        self.stats['blocked'] += 1
