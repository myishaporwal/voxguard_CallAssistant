# VoxGuard functionality & administration fix — TODO

## [x] Identity and branding
- Replace fictional template information (`JD Jordan Davis`, `Northstar CX`) with Myisha Porwal, avatar initials MP, role Administrator, and organization VoxGuard.
- The top-right profile area must display `MP | Myisha Porwal` and `Administrator · VoxGuard`; the whole area must be clickable.
- The profile dropdown must include My Profile, Account Settings, Help & Support, and Sign Out. Implement only supported actions; do not imply authentication or sign-out exists if it has not been implemented.
- Remove fictional names, organizations, and placeholder administrator information throughout the website. Mark any remaining call dataset as demo data and do not present it as production records.

## [x] Administrative header and status
- Replace `MANAGE` with meaningful VoxGuard administration navigation. Configuration opens a working system configuration view; Teams & Access opens a meaningful access-management view; no dead navigation items.
- Show actual API/database health only when connected. Until integration exists, label status as simulated/demo data and do not always claim that all systems are operational.
- Display the actual current date and time, updating correctly.
- The notification bell opens a working panel with meaningful audit/system notifications and a proper empty state when none remain.
- The help icon opens a functional help panel with guidance for Overview, Call Audits, Violation Explorer, Call Detail, and Policies & System Metrics.

## [x] Main navigation and route behavior
- Overview, Call Audits, Violation Explorer, Call Detail, and Policies & System Metrics are clickable, open the correct view, highlight the active page, work from every page, support sensible browser back/forward, and do not lead to blank/broken pages.

## [x] Pagination, search, filtering and sorting
- Every visible page number is a clickable button that changes the actual records shown. Previous, Next, first, last, and ellipsis/range navigation work; current page is highlighted; Previous is disabled on the first page and Next on the last page.
- Pagination is present wherever tables need it, especially Call Audits and Violation Explorer. Page counts and accurate total-record counts update when filters change; a new search/filter resets to page 1.
- Call Audits provides working search, filters, sorting, pagination, clickable call rows to Call Detail, and reset/clear filters.
- Violation Explorer provides working policy and severity filters, search, sorting, pagination, and clickable call references/details. Keep final decisions PASS, ESCALATE, BREACH separate from violation severity.

## [x] Section behavior
- Overview metric cards open relevant filtered views; charts support meaningful filters; recent incidents and Needs Attention items open their call or violation.
- Call Detail supports back navigation, transcript and evidence views, highlighted problematic turns, and clickable policy references.
- Policies & System Metrics includes working tabs, policy detail views, metric filters, and meaningful navigation between policy and system information.
- Administration includes working configuration and access-management views. Do not show unsupported controls as if they work.

## [x] Interaction audit and feedback
- Audit all buttons, links, icons, menus, notifications, help controls, tabs, search, filters, sorting, pagination, table rows, metric cards, chart filters, call IDs, violation references, back buttons, configuration, and access-management links.
- Every element that looks interactive must perform a meaningful action. Decorative/informational elements must not misleadingly look clickable. Do not leave silent no-op buttons.
- Provide appropriate loading, empty, error, success, and disabled states. Do not simulate loading unnecessarily where data is synchronous.

## [x] Preserve approved VoxGuard design and technical boundaries
- Keep the existing approved layout and visual identity: Midnight Black `#0B0B0C`, Pure White `#FFFFFF`, Electric Lime `#C6F432`; Surface `#141416`, Elevated Surface `#1B1B1E`, Subtle Borders `#29292D`, Secondary Text `#A1A1A6`, Muted Text `#707076`.
- Use lime for primary actions/active navigation; white for key content; grey for supporting information; muted green PASS, muted amber ESCALATE, muted red BREACH.
- Avoid a complete redesign or unnecessary animation/decorative effects.
- Keep React/Vite/TypeScript and reusable frontend components. Do not create another backend, database, or audit engine. Keep any API communication isolated in a service layer and use existing FastAPI endpoints only when integration is available. Use mock data honestly until connected; never claim mock interactions are database-connected.

## [x] Required verification
- Test the administrator name/avatar, profile dropdown and only-supported profile actions; notification panel; help panel; updating current date/time; configuration and Teams & Access routes.
- Test all five main sections, browser navigation, every paginator control including ellipsis, and that page changes alter records.
- Test search, filters, reset, sorting, table-to-detail links, back navigation, tabs, and empty states.
- Check all visible interactive elements for dead actions, broken links, console errors, and usable desktop/mobile layouts.
- Report an interaction as fixed only after it has actually been tested; identify any remaining FastAPI/backend integration requirement.

## Verification notes
- `pnpm build` passed after the final application changes.
- Browser-tested identity/menu actions, notifications and empty state, help content, live clock, main/admin navigation and browser history, search/filter/reset/sort, pagination including ellipsis and changed rows, detail/transcript/evidence views, policy references, metric tabs/filters, exports, print, and local preference saving.
- Retested the 30-day Overview default, risk-alert filtering (including the one-notice state), evidence highlighting (two highlighted turns for the sample cancellation call), and a newly added policy reference opening its detail view. All 12 sample finding policy names now have matching policy records.
- A direct unknown-call URL displays a clear not-found state. After clearing prior test output and reloading, the browser console had no application output or errors.
- Desktop and 375×812 mobile screenshots were reviewed for Overview, Call Audits, Violation Explorer, Call Detail, Policies & System Metrics, System Configuration, and Teams & Access.
- Teams & Access is intentionally a read-only demo role-scope view; actual team membership and permission changes require the VoxGuard identity/authentication service. FastAPI, database, authentication, live service-health checks, and production audit data remain unconnected.
