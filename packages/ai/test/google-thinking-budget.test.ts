import { beforeEach, describe, expect, it, vi } from "vitest";

const googleGenAiMock = vi.hoisted(() => ({
	requests: [] as Array<Record<string, unknown>>,
}));

vi.mock("@google/genai", () => {
	class GoogleGenAI {
		models = {
			generateContentStream: async function* (params: Record<string, unknown>) {
				googleGenAiMock.requests.push(params);
				yield {
					responseId: "google-thinking-budget-response-id",
					candidates: [
						{
							content: { parts: [{ text: "ok" }] },
							finishReason: "STOP",
						},
					],
					usageMetadata: {
						promptTokenCount: 1,
						candidatesTokenCount: 1,
						totalTokenCount: 2,
					},
				};
			},
		};
	}

	return { GoogleGenAI };
});

import { getModel } from "../src/models.js";
import { streamSimpleGoogle } from "../src/providers/google.js";
import type { Context } from "../src/types.js";

const context: Context = {
	messages: [{ role: "user", content: "hello", timestamp: Date.now() }],
};

beforeEach(() => {
	googleGenAiMock.requests.length = 0;
});

describe("google thinking budgets", () => {
	it("uses the documented minimum budget for Gemini 2.5 Flash-Lite", async () => {
		const stream = streamSimpleGoogle(getModel("google", "gemini-2.5-flash-lite"), context, {
			apiKey: "test-api-key",
			reasoning: "minimal",
		});

		await stream.result();

		expect(googleGenAiMock.requests).toHaveLength(1);
		expect(googleGenAiMock.requests[0]).toMatchObject({
			model: "gemini-2.5-flash-lite",
			config: {
				thinkingConfig: {
					includeThoughts: true,
					thinkingBudget: 512,
				},
			},
		});
	});

	it("keeps Gemini 2.5 Flash on the lower minimum budget", async () => {
		const stream = streamSimpleGoogle(getModel("google", "gemini-2.5-flash"), context, {
			apiKey: "test-api-key",
			reasoning: "minimal",
		});

		await stream.result();

		expect(googleGenAiMock.requests).toHaveLength(1);
		expect(googleGenAiMock.requests[0]).toMatchObject({
			model: "gemini-2.5-flash",
			config: {
				thinkingConfig: {
					includeThoughts: true,
					thinkingBudget: 128,
				},
			},
		});
	});
});
