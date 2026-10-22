import latentos.contract as contract
import latentos.proto as proto
import latentos.store as store


def fill16(v: UInt8) -> Array[UInt8, 16]:
    var out = Array[UInt8, 16](fill=v)
    return out^


def fill32(v: UInt8) -> Array[UInt8, 32]:
    var out = Array[UInt8, 32](fill=v)
    return out^


def make_identity() -> contract.EngineIdentity:
    var identity = contract.EngineIdentity()
    identity.weights_uuid = fill16(1)
    identity.runtime = fill32(2)
    identity.sigma_id = fill32(0)
    identity.tokenizer_sha = fill32(3)
    return identity^


def make_header(length: Int) -> proto.LatentHeader:
    var header = proto.LatentHeader()
    header.kind = proto.KIND_KV_PAGES
    header.dtype = proto.DTYPE_F32
    header.payload_len = UInt64(length)
    header.weights_uuid = fill16(1)
    header.runtime = fill32(2)
    header.tokenizer_sha = fill32(3)
    return header^


def main() raises:
    var identity = make_identity()
    var limits = store.StoreLimits()
    limits.max_handles = 8
    limits.max_bytes = 1024
    var backend = store.ReferenceStateStore(identity, limits)
    var payload = List[UInt8]()
    payload.append(UInt8(1))
    payload.append(UInt8(2))
    var authority = contract.Authority()
    authority.tenant = "tenant"
    authority.room = "room"
    authority.session = "session"
    authority.sender = "sender"
    authority.recipient = "recipient"
    authority.expires_at_s = 100
    authority.token[0] = 1
    var parent = backend.create(make_header(2), payload, "parent", authority, contract.TIER_DISK, 10)
    var branch = backend.fork(parent, "branch", 11)
    var suffix = List[UInt8]()
    suffix.append(UInt8(9))
    backend.append_branch(branch, suffix, 12)
    var parent_bytes = backend.resume(parent, 13)
    var branch_bytes = backend.resume(branch, 13)
    if len(parent_bytes) != 2 or parent_bytes[0] != 1 or len(branch_bytes) != 3 or branch_bytes[2] != 9:
        raise Error("lifecycle divergence")
    if backend.loaded_weights() != 1:
        raise Error("weight owner changed")
    if not backend.release(branch, 14):
        raise Error("branch release")
    if backend.count() != 1:
        raise Error("parent disappeared with branch")
    if not backend.release(parent, 14):
        raise Error("parent release")
    if backend.count() != 0 or backend.bytes_retained() != 0:
        raise Error("release baseline")
    print("STORE_SMOKE_PASS")
