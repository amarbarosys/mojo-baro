import latentos.contract as contract
import latentos.proto as proto

def main() raises:
    var identity = contract.EngineIdentity()
    identity.weights_uuid[0] = 7
    identity.runtime[0] = 8
    identity.tokenizer_sha[0] = 9
    var capability = contract.CapabilityDescriptor()
    capability.weights_digest[0] = 1
    capability.validate()
    print(capability.to_json())
    var binding = contract.BindingManifest()
    binding.source_dim = 4
    binding.receiver_dim = 3
    binding.positions = 2
    binding.max_payload_bytes = 64
    binding.payload_len = 24
    binding.sender_digest[0] = 1
    binding.receiver_digest[0] = 2
    binding.adapter_digest[0] = 3
    binding.provenance_digest[0] = 4
    binding.expires_at_s = 100
    binding.validate(1)
    print(binding.to_json())
    var header = proto.LatentHeader()
    header.payload_len = 1
    var envelope = contract.StateEnvelope()
    envelope.header = header.copy()
    envelope.payload_len = 1
    envelope.authority.tenant = "tenant"
    envelope.authority.room = "room"
    envelope.authority.session = "session"
    envelope.authority.sender = "sender"
    envelope.authority.recipient = "recipient"
    envelope.authority.expires_at_s = 100
    envelope.authority.token[0] = 1
    envelope.validate_exact(identity, 1, "tenant", "room", "session", "recipient")
    print("CONTRACT_SMOKE_PASS")
