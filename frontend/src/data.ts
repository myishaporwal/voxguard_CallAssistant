export type Decision = 'PASS' | 'ESCALATE' | 'BREACH';
export type Finding = { policy: string; decision: Decision; time: string; quote: string; detail: string };
export type CallRecord = {
  id: string;
  caller: string;
  phone: string;
  team: string;
  date: string;
  duration: string;
  intent: string;
  decision: Decision;
  score: number;
  summary: string;
  findings: Finding[];
  transcript: { speaker: 'Agent' | 'Customer'; time: string; text: string }[];
};

export const calls: CallRecord[] = [
  {
    id: 'VG-28491', caller: 'Demo caller 01', phone: 'Not connected', team: 'Retention', date: 'Sample date', duration: '08:24', intent: 'Plan cancellation', decision: 'BREACH', score: 62,
    summary: 'A retention offer was presented before the required cancellation confirmation. The customer asked twice to proceed with cancellation.',
    findings: [
      { policy: 'Cancellation confirmation', decision: 'BREACH', time: '03:18', quote: 'Before I cancel that, I can move you to our annual plan at a lower rate.', detail: 'Offer introduced before confirming the customer’s intent to cancel.' },
      { policy: 'Customer intent acknowledgement', decision: 'ESCALATE', time: '04:02', quote: 'I understand, but can you just cancel it now?', detail: 'Customer repeated the request after the initial acknowledgement.' },
      { policy: 'Identity verification', decision: 'PASS', time: '00:44', quote: 'I can see the account ending in 1842. Is that correct?', detail: 'Required account verification completed before account-specific details.' },
    ],
    transcript: [
      { speaker: 'Agent', time: '00:12', text: 'Thanks for calling. How can I help today?' },
      { speaker: 'Customer', time: '00:19', text: 'I want to cancel my subscription before it renews next week.' },
      { speaker: 'Agent', time: '00:44', text: 'I can see the account ending in 1842. Is that correct?' },
      { speaker: 'Customer', time: '00:53', text: 'Yes, that’s right.' },
      { speaker: 'Agent', time: '03:18', text: 'Before I cancel that, I can move you to our annual plan at a lower rate.' },
      { speaker: 'Customer', time: '03:42', text: 'I appreciate it, but I just want to cancel.' },
      { speaker: 'Agent', time: '04:02', text: 'I understand. Let me see what I can do.' },
    ],
  },
  {
    id: 'VG-28488', caller: 'Demo caller 02', phone: 'Not connected', team: 'Billing', date: 'Sample date', duration: '06:51', intent: 'Charge dispute', decision: 'ESCALATE', score: 84,
    summary: 'The agent handled the charge dispute correctly, but the call requires review because the refund window was not clearly stated.',
    findings: [
      { policy: 'Refund timeline disclosure', decision: 'ESCALATE', time: '04:11', quote: 'It should show up soon after we submit it.', detail: 'A specific refund window was not provided to the customer.' },
      { policy: 'Identity verification', decision: 'PASS', time: '00:38', quote: 'Could you confirm the billing ZIP code on file?', detail: 'Verification completed before discussing payment activity.' },
    ],
    transcript: [
      { speaker: 'Agent', time: '00:10', text: 'Billing support. How can I help?' },
      { speaker: 'Customer', time: '00:17', text: 'I was charged twice for the same order yesterday.' },
      { speaker: 'Agent', time: '00:38', text: 'Could you confirm the billing ZIP code on file?' },
      { speaker: 'Customer', time: '00:47', text: 'The billing ZIP code is on file.' },
      { speaker: 'Agent', time: '04:11', text: 'I’ve submitted the duplicate charge refund. It should show up soon after we submit it.' },
    ],
  },
  {
    id: 'VG-28482', caller: 'Demo caller 03', phone: 'Not connected', team: 'Sales', date: 'Sample date', duration: '11:06', intent: 'Product inquiry', decision: 'PASS', score: 98,
    summary: 'Clear product explanation, accurate disclosure, and a helpful recap of next steps. No policy issues detected.',
    findings: [
      { policy: 'Product claims disclosure', decision: 'PASS', time: '06:42', quote: 'Results vary by usage, and I can send the full terms after our call.', detail: 'Required limitation and terms disclosure were clearly stated.' },
      { policy: 'Consent to follow-up', decision: 'PASS', time: '09:02', quote: 'Would you like me to email the comparison sheet?', detail: 'Consent was requested before sending a follow-up.' },
    ],
    transcript: [
      { speaker: 'Agent', time: '00:09', text: 'Thank you for calling VoxGuard support. How can I help?' },
      { speaker: 'Customer', time: '00:18', text: 'I’m comparing business plans and had a question about reporting.' },
      { speaker: 'Agent', time: '06:42', text: 'Results vary by usage, and I can send the full terms after our call.' },
      { speaker: 'Customer', time: '09:02', text: 'That would be helpful, please send them over.' },
    ],
  },
  {
    id: 'VG-28477', caller: 'Demo caller 04', phone: 'Not connected', team: 'Support', date: 'Sample date', duration: '04:39', intent: 'Account access', decision: 'PASS', score: 96,
    summary: 'Account recovery followed the approved verification flow and resolved the customer’s access issue.',
    findings: [
      { policy: 'Identity verification', decision: 'PASS', time: '01:03', quote: 'I’ve sent a one-time code to the verified email on file.', detail: 'Approved one-time verification flow followed.' },
      { policy: 'Sensitive data handling', decision: 'PASS', time: '02:15', quote: 'Please don’t share the code with anyone, including me.', detail: 'Customer was reminded to keep their verification code private.' },
    ],
    transcript: [
      { speaker: 'Agent', time: '00:11', text: 'Account support. What can I help with?' },
      { speaker: 'Customer', time: '00:26', text: 'I’m locked out after changing my phone.' },
      { speaker: 'Agent', time: '01:03', text: 'I’ve sent a one-time code to the verified email on file.' },
      { speaker: 'Agent', time: '02:15', text: 'Please don’t share the code with anyone, including me.' },
    ],
  },
  {
    id: 'VG-28465', caller: 'Demo caller 05', phone: 'Not connected', team: 'Retention', date: 'Sample date', duration: '07:18', intent: 'Plan change', decision: 'ESCALATE', score: 81,
    summary: 'The downgrade was processed, though the agent did not confirm the effective date before closing the call.',
    findings: [
      { policy: 'Change effective date', decision: 'ESCALATE', time: '05:49', quote: 'That should be updated for your next bill.', detail: 'The effective date was described ambiguously.' },
      { policy: 'Customer intent acknowledgement', decision: 'PASS', time: '01:22', quote: 'You’d like to move to the basic plan, correct?', detail: 'Agent confirmed the requested plan change before processing.' },
    ],
    transcript: [
      { speaker: 'Agent', time: '00:08', text: 'Thanks for calling. How can I help?' },
      { speaker: 'Customer', time: '00:18', text: 'I’d like to move to the basic plan.' },
      { speaker: 'Agent', time: '01:22', text: 'You’d like to move to the basic plan, correct?' },
      { speaker: 'Agent', time: '05:49', text: 'That should be updated for your next bill.' },
    ],
  },
  {
    id: 'VG-28459', caller: 'Demo caller 06', phone: 'Not connected', team: 'Billing', date: 'Sample date', duration: '05:02', intent: 'Invoice question', decision: 'PASS', score: 99,
    summary: 'The agent explained the invoice line items accurately and confirmed the customer’s understanding.',
    findings: [{ policy: 'Billing explanation', decision: 'PASS', time: '03:10', quote: 'The service credit is applied above the tax line on page two.', detail: 'Charge breakdown was accurate and easy to follow.' }],
    transcript: [
      { speaker: 'Agent', time: '00:07', text: 'Billing support. How can I help?' },
      { speaker: 'Customer', time: '00:14', text: 'Could you help me understand a line on my invoice?' },
      { speaker: 'Agent', time: '03:10', text: 'The service credit is applied above the tax line on page two.' },
    ],
  },
  {
    id: 'VG-28451', caller: 'Demo caller 07', phone: 'Not connected', team: 'Support', date: 'Sample date', duration: '09:34', intent: 'Service complaint', decision: 'BREACH', score: 54,
    summary: 'The caller’s complaint was not acknowledged before a troubleshooting script began. Supervisor follow-up is recommended.',
    findings: [
      { policy: 'Complaint acknowledgement', decision: 'BREACH', time: '02:07', quote: 'Let’s start by restarting the device.', detail: 'Troubleshooting began before acknowledging the reported service disruption.' },
      { policy: 'Escalation offer', decision: 'ESCALATE', time: '06:14', quote: 'I can ask for a supervisor to follow up.', detail: 'Supervisor review was offered late in the conversation.' },
    ],
    transcript: [
      { speaker: 'Customer', time: '00:15', text: 'My service has been down for most of the morning and I’m very frustrated.' },
      { speaker: 'Agent', time: '02:07', text: 'Let’s start by restarting the device.' },
      { speaker: 'Customer', time: '02:23', text: 'I’ve already tried that. I’m trying to report the outage.' },
      { speaker: 'Agent', time: '06:14', text: 'I can ask for a supervisor to follow up.' },
    ],
  },
  {
    id: 'VG-28438', caller: 'Demo caller 08', phone: 'Not connected', team: 'Sales', date: 'Sample date', duration: '07:47', intent: 'Pricing inquiry', decision: 'PASS', score: 95,
    summary: 'Pricing was explained with the required recurring-cost disclosure and no unsupported claims.',
    findings: [{ policy: 'Recurring charge disclosure', decision: 'PASS', time: '04:34', quote: 'The subscription renews monthly at the price we discussed.', detail: 'Recurring pricing was clearly disclosed before the customer decision.' }],
    transcript: [
      { speaker: 'Agent', time: '00:09', text: 'Sales support. How can I help?' },
      { speaker: 'Customer', time: '00:17', text: 'Can you explain the monthly price for the team plan?' },
      { speaker: 'Agent', time: '04:34', text: 'The subscription renews monthly at the price we discussed.' },
    ],
  },
];

export const policies = [
  { id: 'POL-044', name: 'Consent to follow-up', group: 'Customer contact', coverage: 'Request consent before sending follow-up communications', owner: 'Customer Operations', updated: 'Sample revision' },
  { id: 'POL-047', name: 'Customer intent acknowledgement', group: 'Service quality', coverage: 'Acknowledge and confirm the customer’s intent before acting', owner: 'Customer Operations', updated: 'Sample revision' },
  { id: 'POL-052', name: 'Sensitive data handling', group: 'Privacy & security', coverage: 'Keep authentication codes and sensitive data private', owner: 'Trust & Safety', updated: 'Sample revision' },
  { id: 'POL-061', name: 'Change effective date', group: 'Plan changes', coverage: 'Clearly confirm when a plan or account change takes effect', owner: 'Customer Operations', updated: 'Sample revision' },
  { id: 'POL-063', name: 'Billing explanation', group: 'Billing', coverage: 'Explain invoice charges, credits, and adjustments clearly', owner: 'Finance Operations', updated: 'Sample revision' },
  { id: 'POL-072', name: 'Escalation offer', group: 'Escalation', coverage: 'Offer an appropriate escalation when a concern remains unresolved', owner: 'Customer Operations', updated: 'Sample revision' },
  { id: 'POL-081', name: 'Recurring charge disclosure', group: 'Sales conduct', coverage: 'Disclose recurring price and cadence before purchase or renewal', owner: 'Legal & Compliance', updated: 'Sample revision' },
  { id: 'POL-001', name: 'Identity verification', group: 'Account security', coverage: 'Before account-specific information', owner: 'Trust & Safety', updated: 'Sample revision' },
  { id: 'POL-014', name: 'Cancellation confirmation', group: 'Retention', coverage: 'Confirm intent before any retention offer', owner: 'Customer Operations', updated: 'Sample revision' },
  { id: 'POL-022', name: 'Refund timeline disclosure', group: 'Billing', coverage: 'State a specific processing window', owner: 'Finance Operations', updated: 'Sample revision' },
  { id: 'POL-031', name: 'Product claims disclosure', group: 'Sales conduct', coverage: 'Include limits and required terms', owner: 'Legal & Compliance', updated: 'Sample revision' },
  { id: 'POL-038', name: 'Complaint acknowledgement', group: 'Service quality', coverage: 'Acknowledge issue before troubleshooting', owner: 'Customer Operations', updated: 'Sample revision' },
];
