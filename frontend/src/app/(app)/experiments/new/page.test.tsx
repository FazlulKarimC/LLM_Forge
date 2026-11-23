import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import NewExperimentPage from "@/app/(app)/experiments/new/page";

const push = vi.fn();
const apiMocks = vi.hoisted(() => ({
  createExperiment: vi.fn(),
  getAvailableModels: vi.fn(),
  getBenchmarkProfile: vi.fn(),
  runExperiment: vi.fn(),
  resolveRunExperimentCredentials: vi.fn(() => ({})),
  persistCustomProviderCredentials: vi.fn(),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push }),
}));

vi.mock("next/link", () => ({
  default: ({ children, href }: { children: ReactNode; href: string }) => <a href={href}>{children}</a>,
}));

vi.mock("@/lib/api", async () => {
  const actual = await vi.importActual<typeof import("@/lib/api")>("@/lib/api");
  return {
    ...actual,
    createExperiment: apiMocks.createExperiment,
    getAvailableModels: apiMocks.getAvailableModels,
    getBenchmarkProfile: apiMocks.getBenchmarkProfile,
    runExperiment: apiMocks.runExperiment,
    resolveRunExperimentCredentials: apiMocks.resolveRunExperimentCredentials,
    persistCustomProviderCredentials: apiMocks.persistCustomProviderCredentials,
  };
});

function renderPage() {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });

  return render(
    <QueryClientProvider client={queryClient}>
      <NewExperimentPage />
    </QueryClientProvider>,
  );
}

describe("NewExperimentPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiMocks.getBenchmarkProfile.mockResolvedValue({
      max_samples: 20, max_provider_calls: 20, max_seconds: 300, call_timeout_seconds: 30,
      react_max_samples: 5, react_max_iterations: 3, global_concurrency: 1, provider_concurrency: 1,
      rag_enabled: false, enrichment_enabled: false, dataset_counts: { trivia_qa: 100, sample: 10 },
    });
    apiMocks.getAvailableModels.mockResolvedValue({
      models: [
        {
          value: "meta-llama/Llama-3.2-1B-Instruct",
          label: "Llama 3.2 (1B)",
          description: "Fast, efficient default",
        },
      ],
    });
    apiMocks.createExperiment.mockResolvedValue({ id: "exp-1" });
    apiMocks.runExperiment.mockResolvedValue({ id: "exp-1" });
  });

  it("validates an empty experiment name", async () => {
    const { container } = renderPage();

    fireEvent.submit(container.querySelector("form")!);

    expect(await screen.findByText("Benchmark name is required.")).toBeInTheDocument();
    expect(apiMocks.createExperiment).not.toHaveBeenCalled();
  });

  it("enforces backend-aligned cache bounds", async () => {
    const { container } = renderPage();

    fireEvent.change(screen.getByLabelText(/benchmark name/i), { target: { value: "Cache bounds" } });
    fireEvent.click(screen.getByLabelText(/enable caching/i));
    fireEvent.change(screen.getByLabelText(/cache size/i), { target: { value: "10" } });
    fireEvent.submit(container.querySelector("form")!);

    expect(await screen.findByText("Cache size must be between 16 and 2,048.")).toBeInTheDocument();
    expect(apiMocks.createExperiment).not.toHaveBeenCalled();
  });

  it("shows custom provider fields when the dev-only endpoint is selected", async () => {
    renderPage();

    fireEvent.change(screen.getByLabelText(/^provider$/i), { target: { value: "custom" } });

    await waitFor(() => {
      expect(screen.getByLabelText(/base url/i)).toBeInTheDocument();
      expect(screen.getByLabelText(/api key/i)).toBeInTheDocument();
      expect(screen.getByLabelText(/model id/i)).toBeInTheDocument();
    });
  });

  it("creates an auto provider experiment cleanly and supports dynamic RAG enablement", async () => {
    apiMocks.getBenchmarkProfile.mockResolvedValueOnce({
      max_samples: 20, max_provider_calls: 20, max_seconds: 300, call_timeout_seconds: 30,
      react_max_samples: 5, react_max_iterations: 3, global_concurrency: 1, provider_concurrency: 1,
      rag_enabled: true, enrichment_enabled: false, dataset_counts: { trivia_qa: 100, sample: 10 },
    });
    const { container } = renderPage();

    expect(await screen.findByText(/Local RAG is enabled via RAG_ENABLED=true/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/benchmark name/i), {
      target: { value: "Auto adapter run" },
    });
    fireEvent.change(screen.getByLabelText(/retrieval method/i), {
      target: { value: "naive" },
    });
    fireEvent.submit(container.querySelector("form")!);

    await waitFor(() => expect(apiMocks.createExperiment).toHaveBeenCalledTimes(1));

    const request = apiMocks.createExperiment.mock.calls[0][0];
    expect(request.config.provider).toBe("auto");
    expect(request.config.rag).toEqual({ retrieval_method: "naive", top_k: 5 });
    expect(request.config.routing).toBeUndefined();
  });

  it("shows actual selected cases and rejects excessive hosted work", async () => {
    const { container } = renderPage();
    fireEvent.change(screen.getByLabelText(/benchmark name/i), { target: { value: "Budget preview" } });
    fireEvent.change(screen.getByLabelText(/^dataset$/i), { target: { value: "sample" } });
    fireEvent.change(screen.getByLabelText(/^samples$/i), { target: { value: "20" } });
    expect(await screen.findByText(/10 selected cases · at most 10 provider calls/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/^samples$/i), { target: { value: "21" } });
    fireEvent.submit(container.querySelector("form")!);
    expect(await screen.findByText("Samples must be between 1 and 20 for this hosted mode.")).toBeInTheDocument();
    expect(apiMocks.createExperiment).not.toHaveBeenCalled();
  });
});
