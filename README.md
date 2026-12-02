This is Michaela Xie's 02120 Final Project!

Here is the link to the APP: https://02120qsfinalproject-docs.vercel.app/

Click on Try it Yourself
Select the parameters and options as well as frame generation rates in order to run the simulation and download your own video!

The application is able to toggle on different strategies:
- (a) food sharing
- (b) starvation signal relay
- (a+b)
- (swarming): unique to the quorum sensing portion of the simulation
- quorum sensing parameters

What does accomplishes is that you can simulate in your own computer how well food is shared in a bacterial colony, where the concentration of food is, how well cells are able to respond to help their neighbors also survive and not starve.

This project zeros in on the figure that represents the spread of AHL and Lactonase in one of the figures in the paper and adds
these additional strategies to compare.

You can then download different videos for quorum sensing enabled vs not enabled options and see how the colony is able to manage nutrients or allocate them differently. 



Hi, my name is Michaela, and this is my final project.

How do bacteria decide together with and without quorum sensing and how does the effectiveness of different strategies change with quorum sensing added on?

Quorum sensing is a mechanism by which a bacterial community releases molecules called autoinducers that other bacteria uptake. Each autoinducer provides a gauge to the cell density and environmental conditions, and acts like casting a vote to make strategic plans for the whole community. Once enough votes are collected, the threshold is passed and certain genes can be turned on to engage in more specific and targeted strategies.

This mechanism is one that very significantly increases survival of a bacteria community and helps them make biofilms, where the bacteria stick together and create structures that make them attach to surfaces and increase defense against the natural environment as well as the immune system.

We used the following model by Kutter & Maslovskaya (2022) as a positive control. All of the figures below match numerically. However, there was a surprise finding in the middle of the project.

The paper’s model that was released to emulate QS never actually reached the threshold for quorum. The lactonase is an enzyme that breaks down AHL, the autoinducer; however, in the case of this model, lactonase concentration and rate of travel were too strong and put an immediate brake to autoinducer saturation, and the cells nearby never met quorum.

This was fixed in a followup to the simulation where we tweaked the Lactonase Concentrations so that it was possible to reach quorum.

There were then a few different levels we could try out. The colony size and hunger signals with each strategy, and the results when strategies are locked behind a polling threshold until cells are quorate.

If all of the cells were quorate and met the threshold, nothing changes. However, what is interesting is that if it is partially quorate, some cells are now starving because they could not relay nutrients until the threshold is met and so there is more relay of food to areas where there are starvation signals. 

This is particularly effective when swarming is enabled so groups of bacteria try to colonize new patches together.

In order to try this out for yourself, click on "Try it Yourself.

These are several of the options that we discussed which are available. After it is done, you are able to download a video of your simulation!
