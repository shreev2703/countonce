import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AuthNav, shortName } from "./auth-nav";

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

  it("shows a compact avatar + first-name trigger whose panel holds the account, the upload links and Sign out", async () => {
    const { container } = show({ signedIn: true, name: "Ada Lovelace", email: "ada@example.com", picture: "https://lh3.googleusercontent.com/a/p" });
    const trigger = await screen.findByTestId("nav-account");
    expect(trigger).toHaveAttribute("title", "ada@example.com");
    expect(trigger).toHaveAttribute("aria-expanded", "false");
    expect(trigger).toHaveTextContent(/^Ada$/);
    expect(container.querySelector("img")).toHaveAttribute("src", "https://lh3.googleusercontent.com/a/p");
    // Closed: the panel is hidden, so its links are not reachable.
    expect(screen.queryByRole("button", { name: "Sign out Ada Lovelace" })).toBeNull();
    fireEvent.click(trigger);
    expect(trigger).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText("Ada Lovelace")).toBeInTheDocument();
    expect(screen.getByText("ada@example.com")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "New count" })).toHaveAttribute("href", "/new");
    expect(screen.getByRole("link", { name: "History" })).toHaveAttribute("href", "/history");
    expect(screen.getByRole("button", { name: "Sign out Ada Lovelace" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Sign in" })).toBeNull();
    // Escape closes it again.
    fireEvent.keyDown(document, { key: "Escape" });
    expect(trigger).toHaveAttribute("aria-expanded", "false");
  });

  it("falls back to an initial when there is no photo", async () => {
    const { container } = show({ signedIn: true, name: "tester", email: null, picture: null });
    fireEvent.click(await screen.findByTestId("nav-account"));
    await screen.findByRole("button", { name: "Sign out tester" });
    expect(container.querySelector("img")).toBeNull();
    expect(screen.getAllByText("T").length).toBeGreaterThan(0);
  });

  it("shortens long display names to the first word, else the email's local part", () => {
    expect(shortName({ name: 'Shreevatson "Shree" Babu Sreegeetha' })).toBe("Shreevatson");
    expect(shortName({ name: "  ", email: "ada@example.com" })).toBe("ada");
    expect(shortName({})).toBe("Account");
  });
});
