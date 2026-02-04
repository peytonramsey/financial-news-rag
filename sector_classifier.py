"""
Sector classification module for financial news articles.
Maps articles to sectors based on tickers and keywords.
"""

from typing import Dict, List, Optional
import re


# Comprehensive ticker to sector mapping
TICKER_TO_SECTOR = {
    # Technology
    'AAPL': 'Technology', 'MSFT': 'Technology', 'GOOGL': 'Technology', 'GOOG': 'Technology',
    'AMZN': 'Technology', 'META': 'Technology', 'NVDA': 'Technology', 'TSLA': 'Technology',
    'AMD': 'Technology', 'INTC': 'Technology', 'ORCL': 'Technology', 'ADBE': 'Technology',
    'CRM': 'Technology', 'NFLX': 'Technology', 'AVGO': 'Technology', 'QCOM': 'Technology',
    'TXN': 'Technology', 'IBM': 'Technology', 'CSCO': 'Technology', 'NOW': 'Technology',

    # Financial
    'JPM': 'Financial', 'BAC': 'Financial', 'WFC': 'Financial', 'GS': 'Financial',
    'MS': 'Financial', 'C': 'Financial', 'BLK': 'Financial', 'SCHW': 'Financial',
    'AXP': 'Financial', 'V': 'Financial', 'MA': 'Financial', 'PYPL': 'Financial',
    'USB': 'Financial', 'PNC': 'Financial', 'TFC': 'Financial', 'COF': 'Financial',

    # Healthcare
    'UNH': 'Healthcare', 'JNJ': 'Healthcare', 'PFE': 'Healthcare', 'ABBV': 'Healthcare',
    'TMO': 'Healthcare', 'LLY': 'Healthcare', 'MRK': 'Healthcare', 'ABT': 'Healthcare',
    'DHR': 'Healthcare', 'BMY': 'Healthcare', 'AMGN': 'Healthcare', 'CVS': 'Healthcare',
    'GILD': 'Healthcare', 'ISRG': 'Healthcare', 'MDT': 'Healthcare', 'CI': 'Healthcare',

    # Energy
    'XOM': 'Energy', 'CVX': 'Energy', 'COP': 'Energy', 'SLB': 'Energy',
    'EOG': 'Energy', 'PXD': 'Energy', 'MPC': 'Energy', 'PSX': 'Energy',
    'VLO': 'Energy', 'OXY': 'Energy', 'HAL': 'Energy', 'KMI': 'Energy',

    # Consumer
    'WMT': 'Consumer', 'HD': 'Consumer', 'MCD': 'Consumer', 'NKE': 'Consumer',
    'SBUX': 'Consumer', 'TGT': 'Consumer', 'LOW': 'Consumer', 'TJX': 'Consumer',
    'COST': 'Consumer', 'PG': 'Consumer', 'KO': 'Consumer', 'PEP': 'Consumer',

    # Industrial
    'BA': 'Industrial', 'CAT': 'Industrial', 'GE': 'Industrial', 'HON': 'Industrial',
    'UPS': 'Industrial', 'RTX': 'Industrial', 'LMT': 'Industrial', 'DE': 'Industrial',
    'MMM': 'Industrial', 'UNP': 'Industrial', 'FDX': 'Industrial', 'EMR': 'Industrial',

    # Communication Services
    'DIS': 'Media & Telecom', 'CMCSA': 'Media & Telecom', 'T': 'Media & Telecom',
    'VZ': 'Media & Telecom', 'TMUS': 'Media & Telecom', 'CHTR': 'Media & Telecom',
}

# Keyword patterns for sector classification
SECTOR_KEYWORDS = {
    'Technology': [
        'tech', 'software', 'ai', 'artificial intelligence', 'cloud', 'semiconductor',
        'chip', 'computing', 'digital', 'cyber', 'data center', 'saas', 'platform',
        'apple', 'microsoft', 'google', 'amazon', 'meta', 'nvidia', 'tesla',
        'innovation', 'automation', 'blockchain', 'cryptocurrency'
    ],
    'Financial': [
        'bank', 'banking', 'financial', 'finance', 'fed', 'federal reserve',
        'interest rate', 'credit', 'lending', 'mortgage', 'loan', 'investment',
        'jpmorgan', 'goldman', 'wall street', 'trading', 'market', 'exchange',
        'payment', 'visa', 'mastercard', 'capital', 'asset management'
    ],
    'Healthcare': [
        'healthcare', 'health care', 'pharma', 'pharmaceutical', 'drug', 'medicine',
        'medical', 'hospital', 'biotech', 'clinical', 'patient', 'disease',
        'treatment', 'vaccine', 'fda', 'doctor', 'therapy', 'pfizer', 'johnson'
    ],
    'Energy': [
        'oil', 'energy', 'gas', 'natural gas', 'petroleum', 'crude',
        'renewable', 'solar', 'wind', 'exxon', 'chevron', 'fossil fuel',
        'opec', 'drilling', 'refinery', 'pipeline', 'lng', 'electricity'
    ],
    'Consumer': [
        'retail', 'consumer', 'walmart', 'sales', 'spending', 'shopping',
        'store', 'e-commerce', 'ecommerce', 'brand', 'product', 'customer',
        'nike', 'starbucks', 'mcdonalds', 'home depot', 'target', 'groceries'
    ],
    'Industrial': [
        'manufacturing', 'industrial', 'aerospace', 'boeing', 'factory',
        'production', 'machinery', 'equipment', 'supply chain', 'logistics',
        'shipping', 'freight', 'construction', 'caterpillar', 'defense'
    ],
    'Media & Telecom': [
        'telecom', 'telecommunications', 'wireless', 'broadband', '5g',
        'disney', 'comcast', 'verizon', 'at&t', 'streaming', 'media',
        'entertainment', 'network', 'cable', 'satellite'
    ],
    'General Market': [
        'market', 'economy', 'economic', 'inflation', 'gdp', 's&p', 'dow jones',
        'nasdaq', 'stock market', 'indices', 'recession', 'growth', 'unemployment',
        'cpi', 'ppi', 'treasury', 'bonds', 'earnings season', 'volatility'
    ]
}


class SectorClassifier:
    """
    Classifies financial news articles into sectors.
    Uses ticker symbols and keyword matching.
    """

    def __init__(self):
        self.ticker_to_sector = TICKER_TO_SECTOR
        self.sector_keywords = SECTOR_KEYWORDS

    def extract_tickers(self, text: str) -> List[str]:
        """
        Extract potential ticker symbols from text.
        Looks for 1-5 uppercase letter sequences.

        Args:
            text: Text to extract tickers from

        Returns:
            List of potential ticker symbols
        """
        # Match 1-5 uppercase letters (potential tickers)
        pattern = r'\b[A-Z]{1,5}\b'
        matches = re.findall(pattern, text)

        # Filter to only known tickers
        tickers = [m for m in matches if m in self.ticker_to_sector]
        return list(set(tickers))  # Remove duplicates

    def classify_by_keywords(self, text: str) -> Dict[str, int]:
        """
        Score each sector based on keyword matches.

        Args:
            text: Text to analyze

        Returns:
            Dictionary of {sector: match_count}
        """
        text_lower = text.lower()
        sector_scores = {}

        for sector, keywords in self.sector_keywords.items():
            count = sum(1 for keyword in keywords if keyword in text_lower)
            if count > 0:
                sector_scores[sector] = count

        return sector_scores

    def classify_article(self, article: Dict) -> str:
        """
        Classify an article into a sector.

        Priority:
        1. Ticker symbols (most reliable)
        2. Keyword matching in title (weighted higher)
        3. Keyword matching in content
        4. Default to 'General Market'

        Args:
            article: Article dictionary with 'title' and 'content' keys

        Returns:
            Sector name
        """
        title = article.get('title', '')
        content = article.get('content', '')
        combined_text = f"{title} {content}"

        sectors_found = []

        # Strategy 1: Check for tickers
        tickers = self.extract_tickers(combined_text)
        if tickers:
            # Use first ticker's sector (most prominent)
            return self.ticker_to_sector.get(tickers[0], 'General Market')

        # Strategy 2: Check title keywords (higher weight)
        title_scores = self.classify_by_keywords(title)
        if title_scores:
            # Multiply by 3 for title importance
            title_scores = {k: v * 3 for k, v in title_scores.items()}
            sectors_found.append(max(title_scores, key=title_scores.get))

        # Strategy 3: Check content keywords
        content_scores = self.classify_by_keywords(content)
        if content_scores:
            sectors_found.append(max(content_scores, key=content_scores.get))

        # Combine and return most common
        if sectors_found:
            # Return most frequent sector
            return max(set(sectors_found), key=sectors_found.count)

        # Default
        return 'General Market'

    def classify_batch(self, articles: List[Dict]) -> List[str]:
        """
        Classify multiple articles.

        Args:
            articles: List of article dictionaries

        Returns:
            List of sector names
        """
        return [self.classify_article(article) for article in articles]
