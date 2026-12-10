// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package telemetry

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

// toolRound is a model turn calling a tool and the turn answering it, as a
// conversation accumulates them. The response holds size bytes of payload.
func toolRound(id string, size int) []*genai.Content {
	return []*genai.Content{
		{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
			ID: id, Name: "search", Args: map[string]any{"q": id},
		}}}},
		{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
			ID: id, Name: "search", Response: map[string]any{"rows": strings.Repeat("r", size)},
		}}}},
	}
}

func userTurn(text string) *genai.Content {
	return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: text}}}
}

// recordedInput returns the decoded gen_ai.input.messages of a request, failing
// the test when the attribute was not recorded.
func recordedInput(t *testing.T, contents []*genai.Content) []map[string]any {
	t.Helper()
	raw, ok := attrString(requestContentAttributes(&model.LLMRequest{Contents: contents}), genAIInputMessages)
	if !ok {
		t.Fatal("gen_ai.input.messages was dropped")
	}
	if len(raw) > cloudTraceAttributeValueLimit {
		t.Errorf("attribute is %d bytes, over the %d the backend accepts", len(raw), cloudTraceAttributeValueLimit)
	}
	var msgs []map[string]any
	if err := json.Unmarshal([]byte(raw), &msgs); err != nil {
		t.Fatalf("attribute is not valid JSON: %v", err)
	}
	return msgs
}

// messageParts returns the parts of message i.
func messageParts(t *testing.T, msgs []map[string]any, i int) []map[string]any {
	t.Helper()
	raw, _ := msgs[i]["parts"].([]any)
	out := make([]map[string]any, len(raw))
	for j, p := range raw {
		out[j], _ = p.(map[string]any)
	}
	return out
}

// TestOversizedInputIsTrimmedNotDropped is the point of this file: a long
// conversation keeps every turn, in order, and loses only the tail of its
// largest payloads, each of which says so.
func TestOversizedInputIsTrimmedNotDropped(t *testing.T) {
	captureContent(t)
	contents := []*genai.Content{userTurn("what is wrong with ring 12?")}
	for i := range 20 {
		contents = append(contents, toolRound(fmt.Sprintf("c%d", i), 10_000)...)
	}

	msgs := recordedInput(t, contents)

	if len(msgs) != len(contents) {
		t.Fatalf("recorded %d messages, want all %d turns", len(msgs), len(contents))
	}
	if got := messageParts(t, msgs, 0)[0]["content"]; got != "what is wrong with ring 12?" {
		t.Errorf("the question was changed: %v", got)
	}
	var marked int
	for i := 1; i < len(msgs); i++ {
		for _, p := range messageParts(t, msgs, i) {
			if p["type"] == "tool_call_response" && p["truncated"] == true {
				marked++
			}
		}
	}
	if marked == 0 {
		t.Error("no tool response is marked truncated although the conversation was cut to fit")
	}
}

// TestTrimLeavesSmallPayloadsAlone shows the cut falls on the large payload
// only. A small tool result next to a huge one is recorded whole.
func TestTrimLeavesSmallPayloadsAlone(t *testing.T) {
	captureContent(t)
	contents := []*genai.Content{userTurn("status?")}
	contents = append(contents, toolRound("small", 100)...)
	contents = append(contents, toolRound("huge", 300_000)...)

	msgs := recordedInput(t, contents)

	small := messageParts(t, msgs, 2)[0]
	if small["truncated"] != nil {
		t.Errorf("a 100-byte result was marked truncated: %v", small)
	}
	if resp, _ := small["response"].(map[string]any); resp["rows"] != strings.Repeat("r", 100) {
		t.Errorf("the small result was changed: %v", small["response"])
	}
	huge := messageParts(t, msgs, 4)[0]
	if huge["truncated"] != true {
		t.Errorf("the 300 KB result is not marked truncated: %.120v", huge)
	}
	head, _ := huge["response"].(string)
	if !strings.HasPrefix(head, `{"rows":"rrrr`) {
		t.Errorf("the truncated result is not a prefix of the original payload: %.60q", head)
	}
}

// TestTrimCapsLargePayloadsEqually keeps one very large result from taking the
// budget of the others: every payload above the cap is cut to the same length.
func TestTrimCapsLargePayloadsEqually(t *testing.T) {
	captureContent(t)
	contents := []*genai.Content{userTurn("q")}
	for i, size := range []int{50_000, 100_000, 200_000} {
		contents = append(contents, toolRound(fmt.Sprintf("c%d", i), size)...)
	}

	msgs := recordedInput(t, contents)

	var lengths []int
	for i := 1; i < len(msgs); i++ {
		for _, p := range messageParts(t, msgs, i) {
			if head, ok := p["response"].(string); ok && p["type"] == "tool_call_response" {
				lengths = append(lengths, len(head))
			}
		}
	}
	if len(lengths) != 3 || lengths[0] != lengths[1] || lengths[1] != lengths[2] {
		t.Errorf("truncated payload lengths = %v, want three equal caps", lengths)
	}
}

// TestTrimDoesNotCutInsideARune covers text parts: a cut multi-byte character
// would make the attribute invalid UTF-8, which OTLP exporters reject.
func TestTrimDoesNotCutInsideARune(t *testing.T) {
	captureContent(t)
	original := strings.Repeat("é", 100_000)

	msgs := recordedInput(t, []*genai.Content{userTurn(original)})

	p := messageParts(t, msgs, 0)[0]
	content, _ := p["content"].(string)
	if !utf8.ValidString(content) || !strings.HasPrefix(original, content) {
		t.Errorf("trimmed text is not a clean prefix of the original (%d bytes)", len(content))
	}
	if p["truncated"] != true || p["type"] != "text" {
		t.Errorf("trimmed text part = %.80v, want type text and truncated true", p)
	}
}

// TestAttributeThatFitsIsRecordedVerbatim guards the common case: nothing is
// cut, and nothing is marked, when the conversation fits.
func TestAttributeThatFitsIsRecordedVerbatim(t *testing.T) {
	captureContent(t)
	contents := []*genai.Content{userTurn("hi")}
	contents = append(contents, toolRound("c0", 20_000)...)

	raw, _ := attrString(requestContentAttributes(&model.LLMRequest{Contents: contents}), genAIInputMessages)

	if strings.Contains(raw, `"truncated"`) || !strings.Contains(raw, strings.Repeat("r", 20_000)) {
		t.Error("a conversation that fits was altered")
	}
}

// TestOversizedAttributeIsDroppedWhenTrimmingCannotHelp keeps the old behavior
// for the one case a payload cap cannot fix: the structure itself (turns and
// small parts) is over the limit.
func TestOversizedAttributeIsDroppedWhenTrimmingCannotHelp(t *testing.T) {
	captureContent(t)
	var contents []*genai.Content
	for range 40_000 {
		contents = append(contents, userTurn("x"))
	}

	attrs := requestContentAttributes(&model.LLMRequest{Contents: contents})

	if got, ok := attrString(attrs, genAIInputMessages); ok {
		t.Errorf("an attribute of %d bytes was recorded, want it dropped", len(got))
	}
}
