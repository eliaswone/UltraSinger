"""Process-wide singletons created in the FastAPI lifespan."""


class Runtime:
    store = None
    hub = None
    runner = None
    queue = None


runtime = Runtime()
