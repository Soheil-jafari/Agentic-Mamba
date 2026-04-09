"""
Multi-Agent System (MAS) module.

Implements a decentralised fleet of Engine Agents that coordinate through
a shared Blackboard communication bus under a Maintenance Coordinator Agent.

Architecture:
    EngineAgent (×N)  ──bid──▶  BlackboardBus  ◀──read──  CoordinatorAgent
                                      │
                                 decision POST
                                      │
                              All agents read result
"""
