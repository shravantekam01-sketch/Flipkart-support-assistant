from __future__ import annotations

import re
from typing import List

POLICY_DOCS = [
    {
        'doc_id': 'doc_01',
        'title': 'Apparel return window',
        'content': 'Apparel items can be returned within 7 days of delivery if the product is unused, in its original packaging, and the label is intact. This applies to garments such as shirts, dresses, and jackets. If the item is damaged or materially different from the listing, the return can be filed even before the standard window ends.'
    },
    {
        'doc_id': 'doc_02',
        'title': 'Footwear return policy',
        'content': 'Footwear returns are accepted within 7 days of delivery for size or fit issues, unless the product has been worn outside the home. Items with manufacturing defects are eligible for a faster replacement review. This policy helps protect against returns caused by fit mismatch while keeping genuine defective products covered.'
    },
    {
        'doc_id': 'doc_03',
        'title': 'Electronics return policy',
        'content': 'Electronics can be returned within 10 days of delivery if the product is sealed, undamaged, and matches the listing. Products that are opened or used may still be eligible for inspection-based review, but they are not automatically accepted for return. This rule exists to avoid misuse of the return window on items with clear wear or tampering.'
    },
    {
        'doc_id': 'doc_04',
        'title': 'Home and kitchen return policy',
        'content': 'Home and kitchen items can be returned within 7 days of delivery if they are unused and in original condition. Items that are damaged during transit or missing accessories can be returned even if a small delivery delay occurred. Reverse pickup is usually arranged for eligible non-fulfilled cases.'
    },
    {
        'doc_id': 'doc_05',
        'title': 'Beauty and grooming policy',
        'content': 'Beauty products are eligible for return only when the seal remains intact and the item has not been used. Products opened or expended in transit are treated as non-returnable unless there is a quality defect. This keeps hygiene standards consistent across skincare and personal-care categories.'
    },
    {
        'doc_id': 'doc_06',
        'title': 'COD refund timeline',
        'content': 'Cash on Delivery refunds are usually processed back to the original payment method within 5 to 7 business days after return approval. If a customer paid via a wallet or UPI transaction linked to the order, the refund is generally returned to that instrument sooner. COD refunds require the pickup completion and successful item verification before the payment is released.'
    },
    {
        'doc_id': 'doc_07',
        'title': 'Prepaid refund timing',
        'content': 'Prepaid orders are refunded to the card, UPI account, or wallet used during checkout within 3 to 5 business days after the return is approved. Refunds may be delayed slightly if the bank or payment partner is still processing the reversal. The support team should not promise a fixed exact date without checking the partner settlement status.'
    },
    {
        'doc_id': 'doc_08',
        'title': 'Delivery SLA',
        'content': 'Standard Flipkart delivery promises are usually within 3 to 7 days depending on the pin code and logistics partner. Metro orders may be delivered faster while remote courier routes can take longer. If the item is not delivered within the promised window, the customer may request a status update and a seller- or hub-level escalation.'
    },
    {
        'doc_id': 'doc_09',
        'title': 'Delayed delivery support',
        'content': 'If a shipment misses the promised delivery date, the case should be reviewed for a delay note, weather disruption, or failed delivery attempt. Support can provide a tracking update and, when applicable, arrange a re-attempt or manual escalation. Delivery delays do not automatically extend the return window unless the carrier confirms non-delivery.'
    },
    {
        'doc_id': 'doc_10',
        'title': 'Reverse pickup eligibility',
        'content': 'Reverse pickup is available for eligible returns when the product is in acceptable condition and the return is filed through the official order flow. Items reported as damaged, wrong, or counterfeit may qualify for a free pickup even if the product is not unopened. In general, returning an item through the in-app return workflow is the premium route for both speed and verification.'
    },
    {
        'doc_id': 'doc_11',
        'title': 'Damaged in transit',
        'content': 'Items damaged in transit can be reported immediately and may be eligible for a replacement or refund even if the usual return window is close to expiring. The support team should ask for photos of the package and the product, then verify the condition before approving the claim. This is treated as a quality and logistics issue rather than a simple buyer remorse case.'
    },
    {
        'doc_id': 'doc_12',
        'title': 'Size and fit issues',
        'content': 'Size and fit complaints are handled as valid return reasons for apparel and footwear if the product is still in sellable condition. The customer should provide a clear fit issue such as size mismatch or incorrect product dimensions. The case may be approved without a full product defect investigation when the return reason is consistent with the listing and the item is not worn outside home.'
    },
]

RETRIEVAL_ANSWER_KEY = {
    'What is the return window for shoes?': ['doc_02'],
    'When will a COD refund be sent back after return approval?': ['doc_06'],
    'How long do prepaid refunds usually take?': ['doc_07'],
    'Is reverse pickup allowed for damaged electronics?': ['doc_10', 'doc_11'],
    'What delivery promise should I tell a customer about a standard order?': ['doc_08'],
}


def chunk_documents(documents: List[dict]) -> List[dict]:
    chunks: List[dict] = []
    for doc in documents:
        sentences = re.split(r'(?<=[.!?])\s+', doc['content'].strip())
        for idx, sentence in enumerate(sentences):
            if sentence:
                chunks.append({
                    'chunk_id': f"{doc['doc_id']}_{idx}",
                    'doc_id': doc['doc_id'],
                    'title': doc['title'],
                    'text': sentence,
                })
    return chunks
