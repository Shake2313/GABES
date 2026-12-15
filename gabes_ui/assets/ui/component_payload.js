// Decode binary or JSON-string Streamlit v2 payloads; pass plain objects through.
const componentPayloadDecoder = new TextDecoder();

export function decodeComponentData(raw) {
  if (typeof raw === 'string') return JSON.parse(raw);
  if (ArrayBuffer.isView(raw)) {
    return JSON.parse(componentPayloadDecoder.decode(
      new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength)
    ));
  }
  if (raw instanceof ArrayBuffer || Object.prototype.toString.call(raw) === '[object ArrayBuffer]') {
    return JSON.parse(componentPayloadDecoder.decode(new Uint8Array(raw)));
  }
  return raw;
}
