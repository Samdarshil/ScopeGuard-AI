# OrderDesk: Approved Project Scope (Phase 1)

> Sample data. "OrderDesk" and its client "Northgate Supplies" are fictional and exist only to demonstrate ScopeGuard.

> OrderDesk is a responsive web portal where business customers of a distributor browse the catalogue, place orders, pay online and follow their orders. Administrators manage products, users and orders.

## Authentication

### AUTH-001: Email and password login
Users shall sign in with an email address and password.

Acceptance criteria:
- A registered user with a valid email and password reaches their dashboard.
- Invalid credentials show a generic error that does not reveal whether the account exists.
- The account is locked for 15 minutes after 5 consecutive failed attempts.

### AUTH-002: Password reset
Users can reset a forgotten password through a link sent to their registered email address.

Acceptance criteria:
- The reset link expires after 30 minutes.
- The reset link can be used only once.

### AUTH-003: Session management
Users can sign out, and idle sessions end automatically.

Acceptance criteria:
- A session expires after 30 minutes of inactivity.
- Signing out invalidates the session immediately.

## User Management

### USER-001: User roles
The portal has two roles: Customer and Administrator.

Acceptance criteria:
- Customers can see only their own company's orders and invoices.
- Administrators can manage all products, users and orders.

### USER-002: User invitations
Administrators create accounts by inviting users by email. Invited users set their own password.

Acceptance criteria:
- An invitation expires after 7 days.
- There is no public self-registration.

### USER-003: Profile management
Users can view and update their name, phone number and delivery address.

Acceptance criteria:
- Changes to the sign-in email address are made by an administrator.

## Catalogue and Search

### SRCH-001: Product search
Users can search the catalogue by product name or SKU.

Acceptance criteria:
- Results appear within 2 seconds for a catalogue of up to 10,000 products.
- A clear message is shown when nothing matches.

### SRCH-002: Search filters
Users can filter search results by category and availability.

## Orders

### ORD-001: Cart and order placement
Customers can add products to a cart and place an order.

Acceptance criteria:
- Each order receives a unique order number.
- Stock availability is checked when the order is placed.

### ORD-002: Order history and status
Customers can view their past orders and the current status of each one.

Acceptance criteria:
- Statuses are Placed, Confirmed, Dispatched, Delivered and Cancelled.

### ORD-003: Order cancellation
Customers can cancel an order while its status is Placed.

Acceptance criteria:
- Once an order is Confirmed, the customer can no longer cancel it.

## Payments

### PAY-001: Online payment
Customers pay for orders by card or UPI through a single payment gateway.

Acceptance criteria:
- The payment status is recorded against the order.
- A failed payment can be retried.

### PAY-002: Invoices
A PDF invoice is generated for every paid order.

Acceptance criteria:
- Customers can download their invoices from the order history.

## Notifications

### NOTF-001: Order notifications
Users receive notifications about their orders.

Acceptance criteria:
- An email is sent when an order is placed, confirmed and dispatched.

### NOTF-002: In-app notification list
Signed-in users can see a list of their recent order notifications.

Acceptance criteria:
- The list shows the 20 most recent notifications.

## Dashboard

### DASH-001: Customer dashboard
After signing in, customers see their open orders, recent orders and outstanding invoices.

### DASH-002: Administrator dashboard
Administrators see today's order count, orders awaiting confirmation and low-stock products.

## Reporting

### REP-001: Monthly report export
Users can export monthly reports as CSV.

Acceptance criteria:
- The report lists each order's date, number, customer and total.
- The export is available from the Reports section of the dashboard.

### REP-002: Sales summary
Administrators can view a monthly sales summary broken down by product category.

## Administration

### ADM-001: Product management
Administrators can create, edit and deactivate products, including price and stock quantity.

### ADM-002: Order processing
Administrators can confirm and dispatch orders and mark them as delivered.

### ADM-003: Bulk product import
Administrators can import products from a CSV file.

Acceptance criteria:
- Files up to 5 MB are accepted.
- Rows with errors are reported and skipped.

### ADM-004: Audit log
Administrator actions on users, products and orders are recorded in an audit log.

## Integrations

### INT-001: Accounting export
Administrators can export paid invoices as a CSV file formatted for import into accounting software.

Acceptance criteria:
- The export is a manual download; there is no live connection to the accounting system.

### INT-002: Transactional email service
Email is sent through a single third-party email delivery provider.

## Security

### SEC-001: Data protection
All traffic uses HTTPS and passwords are stored only as salted hashes.

### SEC-002: Access control
Role-based access control is enforced on the server for every request.

### SEC-003: Rate limiting
Sign-in and password reset requests are rate limited.

## Deployment

### DEP-001: Environments and releases
The portal is deployed to staging and production environments on one cloud provider.

Acceptance criteria:
- Merges to the main branch deploy to staging automatically.
- Production releases require manual approval.

### DEP-002: Backups
The database is backed up daily.

Acceptance criteria:
- Backups are retained for 14 days.

## Analytics

### ANL-001: Usage analytics
The portal records page views and completed orders.

## Open Items

### OPEN-001: Courier tracking
Whether customers can see courier tracking details for dispatched orders is still to be confirmed.

### OPEN-002: Credit terms
Whether selected customers may place orders on account and pay later is under discussion.

## Out of Scope

- EXC-001: Native mobile applications for iOS or Android.
- EXC-002: Currencies other than INR and languages other than English.
- EXC-003: Live chat and chatbot support.
- EXC-004: Automatic or two-way synchronisation with accounting or ERP systems.
- EXC-005: Marketplace features such as third-party sellers.
