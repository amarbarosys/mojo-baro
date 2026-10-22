import latentos.contract as contract
import latentos.proto as proto
import latentos.client as client
import latentos.store as store


def fill16(v: UInt8) -> Array[UInt8, 16]:
    return Array[UInt8, 16](fill=v)


def fill32(v: UInt8) -> Array[UInt8, 32]:
    return Array[UInt8, 32](fill=v)


def main() raises:
    var identity = contract.EngineIdentity()
    identity.weights_uuid = fill16(1)
    identity.runtime = fill32(2)
    identity.tokenizer_sha = fill32(3)
    var limits = store.StoreLimits()
    limits.max_handles = 8
    limits.max_bytes = 1024
    var api = client.LatentOSClient(identity, limits)
    var authority = contract.Authority()
    authority.tenant = "tenant"
    authority.room = "room"
    authority.session = "session"
    authority.sender = "sender"
    authority.recipient = "recipient"
    authority.expires_at_s = 100
    authority.token[0] = 1
    var header = proto.LatentHeader()
    header.kind = proto.KIND_KV_PAGES
    header.dtype = proto.DTYPE_F32
    header.weights_uuid = fill16(1)
    header.runtime = fill32(2)
    header.tokenizer_sha = fill32(3)
    var payload = List[UInt8]()
    payload.append(4)
    payload.append(5)
    var parent = api.create(header, payload, authority, "parent", contract.TIER_DISK, 1)
    var branch = api.fork(parent, "branch", 2)
    var suffix = List[UInt8]()
    suffix.append(6)
    api.append_branch(branch, suffix, 3)
    var got = api.resume(branch, 4)
    if len(got) != 3 or got[2] != 6:
        raise Error("client branch")
    var exported = api.export(branch, 5)
    var imported = api.import_exact(exported, 6)
    if api.count() != 3:
        raise Error("client import")
    if not api.release(imported, 7):
        raise Error("client release imported")
    if not api.release(branch, 7):
        raise Error("client release branch")
    if not api.release(parent, 7):
        raise Error("client release parent")
    if api.retained_bytes() != 0 or api.loaded_weights() != 1:
        raise Error("client baseline")
    print(api.describe())
    print("CLIENT_SMOKE_PASS")
