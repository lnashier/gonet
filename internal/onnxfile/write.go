package onnxfile

import "encoding/binary"

// Message is a message in the Protocol Buffers format that ONNX files use. The
// numbers of fields come from onnx.proto in the ONNX project.
type Message []byte

// Integer adds an integer field.
func (m *Message) Integer(field int, v uint64) {
	*m = binary.AppendUvarint(*m, uint64(field)<<3)
	*m = binary.AppendUvarint(*m, v)
}

// Fixed adds a field with a number of 4 bytes, such as a float32.
func (m *Message) Fixed(field int, bits uint32) {
	*m = binary.AppendUvarint(*m, uint64(field)<<3|5)
	*m = binary.LittleEndian.AppendUint32(*m, bits)
}

// Bytes adds a field with bytes or another message.
func (m *Message) Bytes(field int, v []byte) {
	*m = binary.AppendUvarint(*m, uint64(field)<<3|2)
	*m = binary.AppendUvarint(*m, uint64(len(v)))
	*m = append(*m, v...)
}

// Text adds a field with text.
func (m *Message) Text(field int, v string) { m.Bytes(field, []byte(v)) }
