class EmptyHitList(ValueError):
    """
    Raised when GDC API returns an empty hit list
    """

    def __init__(self, message):
        super().__init__(message)
