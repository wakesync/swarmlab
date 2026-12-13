// Independent check of public, deterministic test keys only.
import assert from 'node:assert/strict';
import {createHash, createPrivateKey, sign} from 'node:crypto';
import {readFileSync} from 'node:fs';
const read = id => readFileSync(new URL(`../tests/fixtures/jobticket/${id}.json`, import.meta.url), 'utf8');
const seeds = JSON.parse(read('seeds'));
const expected = JSON.parse(read('expected'));
const hash = data => createHash('sha256').update(data).digest('hex');
function parse(raw) {
  let i = 0;
  function token(re) {
    re.lastIndex = i;
    const match = re.exec(raw);
    assert(match);
    i = re.lastIndex;
    return match[0];
  }
  function value(depth) {
    assert(depth < 5);
    if (raw[i] === '"') return token(/"[ !#-\[\]-~]*"/y).slice(1,-1);
    if (raw[i] !== '{') {
      const n = BigInt(token(/0|[1-9][0-9]*/y));
      assert(n <= 9007199254740991n);
      return Number(n);
    }
    i++;
    const obj = Object.create(null);
    let prev = '';
    do {
      const k = token(/"[a-z0-9_]+"/y).slice(1,-1);
      assert(k > prev);
      prev = k;
      token(/:/y);
      obj[k] = value(depth+1);
    } while (token(/[,}]/y) === ',');
    return obj;
  }
  const result = value(0);
  assert.equal(i,raw.length);
  return result;
}
for (const raw of JSON.parse(read('negatives')).raw) {
  assert.throws(() => assert.equal(parse(raw).v,1));
}
for (const [id,domain,key,field] of [
  ['t1','jobticket','ticket','ticket_id'],['t2','jobticket','ticket','ticket_id'],
  ['u1','usage-receipt','receipt','receipt_id'],['e1','commit-evidence','evidence','evidence_id'],
  ['n1','nonredemption','evidence','evidence_id'],['d1','settlement-ack','ack','ack_id']]) {
  const msg = Buffer.from(`swarmlab.${domain}.v1\n${JSON.stringify(parse(read(id)))}`);
  const priv = createPrivateKey({format:'der',type:'pkcs8',key:Buffer.from('302e020100300506032b657004220420'+seeds[key],'hex')});
  const sig = sign(null,msg,priv);
  assert.equal(hash(msg),expected[id][field]);
  assert.equal(sig.toString('hex'),expected[id].sig_hex);
  if (expected[id].sig_b64url) assert.equal(sig.toString('base64url'),expected[id].sig_b64url);
}
const {epoch,exec,ticket} = parse(read('e1'));
const {manifest} = parse(read('r1'));
const request = hash('swarmlab.job-request.v1\n'+read('r1'));
assert.equal(request,expected.r1.request_digest);
assert.equal(hash('swarmlab.launch.v1\n'+JSON.stringify({epoch,exec,manifest,request,ticket})),expected.r1.launch_digest);
console.log('JobTicket vectors match');
