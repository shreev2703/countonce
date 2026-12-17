import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AuthNav } from "./auth-nav";

let path = "/research";
vi.mock("next/navigation", () => ({ usePathname: () => path }));

function show(me: object) {
  vi.stubGlobal("fetch", vi.fn(async () => Response.json(me)));
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <AuthNav />
    </QueryClientProvider>,
  );
}

describe("AuthNav", () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    path = "/research";
  });

  it("shows Sign in, returning to the current page, when signed out", async () => {
    show({ signedIn: false });
    const link = await screen.findByRole("link", { name: "Sign in" });
    expect(link).toHaveAttribute("href", "/signin?next=%2Fresearch");
  });

  it("shows no Sign in link on the sign-in page itself", async () => {
    path = "/signin";
    const { container } = show({ signedIn: false });
    await vi.waitFor(() => expect(container.querySelector("[aria-hidden=true]")).toBeNull());
    expect(screen.queryByRole("link", { name: "Sign in" })).toBeNull();
  });

  it("shows the Google account, its photo, the upload links and Sign out when signed in", async () => {
    const { container } = show({ signedIn: true, name: "Ada Lovelace", email: "ada@example.com", picture: "https://lh3.googleusercontent.com/a/p" });
    expect(await screen.findByRole("button", { name: "Sign out Ada Lovelace" })).toBeInTheDocument();
    expect(screen.getByText("Ada Lovelace")).toBeInTheDocument();
    expect(screen.getByTestId("nav-account")).toHaveAttribute("title", "ada@example.com");
    expect(container.querySelector("img")).toHaveAttribute("src", "https://lh3.googleusercontent.com/a/p");
    expect(screen.getByRole("link", { name: "New count" })).toHaveAttribute("href", "/new");
    expect(screen.getByRole("link", { name: "History" })).toHaveAttribute("href", "/history");
    expect(screen.queryByRole("link", { name: "Sign in" })).toBeNull();
  });

  it("falls back to an initial when there is no photo", async () => {
    const { container } = show({ signedIn: true, name: "tester", email: null, picture: null });
    await screen.findByRole("button", { name: "Sign out tester" });
    expect(container.querySelector("img")).toBeNull();
    expect(screen.getByText("T")).toBeInTheDocument();
  });
});
