package main

import (
	"regexp"
	"strings"
	"unicode/utf8"
)

const (
	maxKeytermRunes = 50
	maxKeytermWords = 5
)

var (
	// OpenWhispr Whisper Chinese script bias prefixes (from src/utils/chineseScript.js).
	whisperBiasPrefixes = []string{
		"以下是简体中文。语言、学习、软件、网络。",
		"以下是繁體中文。語言、學習、軟體、網路。",
	}
	promptSplitRe = regexp.MustCompile(`[,，\r\n]+`)
	// Brackets and backslashes are replaced with spaces so code-like terms
	// (e.g. "List<String>", "arr[0]", "<div>") become clean spoken phrases.
	keytermBracketsRe = regexp.MustCompile(`[<>{}\[\]\\]+`)
	// Non-whitespace ASCII control characters (including DEL) are stripped.
	keytermControlRe = regexp.MustCompile("[\x00-\x08\x0e-\x1b\x7f]+")
	// Matches ECMAScript \s (including U+FEFF BOM) plus U+001C..U+001F and U+0085.
	keytermWhitespaceRe = regexp.MustCompile("[\t\n\v\f\r \\x1c-\\x1f\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]+")
)

// parsePromptToKeyterms converts OpenWhispr's Whisper `prompt` (plus optional `keywords[]`)
// into deduplicated, normalized keyterms shared by ElevenLabs and OpenRouter adapters.
func parsePromptToKeyterms(prompt string, extraKeywords []string, maxTerms int) []string {
	if maxTerms <= 0 {
		return nil
	}

	rawTerms := make([]string, 0, len(extraKeywords)+16)
	rawTerms = append(rawTerms, extraKeywords...)

	cleaned := strings.TrimSpace(prompt)
	for _, prefix := range whisperBiasPrefixes {
		if strings.HasPrefix(cleaned, prefix) {
			cleaned = strings.TrimSpace(strings.TrimPrefix(cleaned, prefix))
		}
	}
	if cleaned != "" {
		rawTerms = append(rawTerms, promptSplitRe.Split(cleaned, -1)...)
	}

	seen := make(map[string]struct{}, min(len(rawTerms), maxTerms))
	terms := make([]string, 0, min(len(rawTerms), maxTerms))
	for _, raw := range rawTerms {
		term := normalizeKeyterm(raw)
		if term == "" {
			continue
		}
		dedupeKey := strings.ToLower(term)
		if _, exists := seen[dedupeKey]; exists {
			continue
		}
		seen[dedupeKey] = struct{}{}
		terms = append(terms, term)
		if len(terms) >= maxTerms {
			break
		}
	}
	return terms
}

func normalizeKeyterm(raw string) string {
	term := keytermControlRe.ReplaceAllString(raw, "")
	term = keytermBracketsRe.ReplaceAllString(term, " ")
	term = strings.TrimSpace(keytermWhitespaceRe.ReplaceAllString(term, " "))
	if term == "" || utf8.RuneCountInString(term) > maxKeytermRunes {
		return ""
	}
	if strings.Count(term, " ")+1 > maxKeytermWords {
		return ""
	}
	return term
}
