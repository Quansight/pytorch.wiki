# Introduction
If a CircleCI build fails, one can easily reproduce by SSH-ing directly into the machine used on CI. This requires you to be in the `pytorch` team on GitHub.

To SSH in, the only requirement is that you have an [SSH public key added to your GitHub user account](hhttps://docs.github.com/en/github/authenticating-to-github/adding-a-new-ssh-key-to-your-github-account), and access to an SSH client which can use the said key. For Windows builds, it's necessary to instead [use a personal access token](https://docs.github.com/en/github/authenticating-to-github/creating-a-personal-access-token).

To enable SSH on a given job, you can go to the CircleCI job you'd like to re-run, click on the rerun dropdown, and then click Rerun job with SSH.

![](https://i.imgur.com/GrJ1G2P.png)

After this, the job will restart, and there will be an extra step in the job, named "Enable SSH". Expanding this will reveal instructions and an IP address/port for connecting to the CI job.

## Getting into the Docker container
Once the job has re-run, you may need to wait a bit before the Docker container where the CI will run is up. Once it is, you can type `docker ps` to get the name of the container, and then do `docker exec -it <container-name> /bin/bash` to drop into a shell inside the Docker container. This will allow you to play around and reproduce the error.